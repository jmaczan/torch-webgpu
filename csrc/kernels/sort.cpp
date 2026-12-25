#include "kernels/sort.h"

#include "core/allocator.h"
#include "core/binding_set.h"
#include "core/context.h"
#include "core/kernel.h"
#include "kernels/elementwise.h"
#include "kernels/iter_layout.h"
#include "kernels/math.h"
#include "kernels/wgsl.h"

#include <c10/util/Exception.h>

#include <sstream>

namespace torch_webgpu::kernels
{
    namespace
    {
        constexpr uint32_t kWG = 256;
        // Key ordering helpers: NaN is the largest value.
        std::string key_ops(CT ct)
        {
            std::string T = wgsl::type_name(ct);
            if (ct == CT::F32)
                return "fn key_lt(x: f32, y: f32) -> bool { return (!isnan_f(x) && isnan_f(y)) || x < y; }\n"
                       "fn key_eq(x: f32, y: f32) -> bool { return x == y || (isnan_f(x) && isnan_f(y)); }\n";
            if (ct == CT::I64)
                return "fn key_lt(x: i64, y: i64) -> bool { return i64_lt(x, y); }\n"
                       "fn key_eq(x: i64, y: i64) -> bool { return i64_eq(x, y); }\n";
            return "fn key_lt(x: " + T + ", y: " + T + ") -> bool { return x < y; }\n"
                                                        "fn key_eq(x: " + T + ", y: " + T + ") -> bool { return x == y; }\n";
        }

        int64_t next_pow2(int64_t n)
        {
            int64_t p = 1;
            while (p < n)
                p <<= 1;
            return p;
        }
    }

    // Bitonic sort of (key, index) elements: keys become unsigned integers
    // whose order is the requested one (NaN largest, -0 == 0, complemented for
    // descending sorts), ties compare the index, which makes the sort stable.
    // The sorted values are fetched from `keys` by index.
    void run_sort_rows(const at::Tensor &keys, const at::Tensor &values, const at::Tensor &indices, bool descending)
    {
        TORCH_INTERNAL_ASSERT(keys.dim() == 2 && keys.is_contiguous() && values.is_contiguous() && indices.is_contiguous());
        TORCH_INTERNAL_ASSERT(values.scalar_type() == keys.scalar_type());
        const int64_t R = keys.size(0), n = keys.size(1);
        if (R == 0 || n == 0)
            return;
        const int64_t N = next_pow2(n);
        const bool wide = keys.scalar_type() == at::kLong, idx64 = indices.scalar_type() == at::kLong;
        TORCH_INTERNAL_ASSERT(wide || keys.scalar_type() == at::kFloat || keys.scalar_type() == at::kInt);
        checked_u32(R * N, "sort size");

        // Elements a workgroup sorts in shared memory (at most the spec's
        // minimum of 16 KiB; larger blocks were slower).
        constexpr int64_t kBlock = 1024;
        const int64_t LB = std::min(kBlock, N), esize = wide ? 16 : 8;

        const std::string E = wide ? "vec4<u32>" : "vec2<u32>";
        // gt(a, b): a belongs after b in ascending order of the elements.
        const std::string gt = wide ? "fn gt(a: vec4<u32>, b: vec4<u32>) -> bool {\n"
                                      "    return a.x > b.x || (a.x == b.x && (a.y > b.y || (a.y == b.y && a.z > b.z)));\n}\n"
                                    : "fn gt(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x > b.x || (a.x == b.x && a.y > b.y); }\n";

        // Rows padded to a power of two, as elements (unless one shared-memory
        // pass does it all). Padding has the largest key and index.
        at::Tensor elems = N > LB ? at::empty({R * N * esize / 4}, keys.options().dtype(at::kInt)) : at::Tensor();

        // Strides below LB run inside a workgroup, one dispatch for all of
        // them. The first pass encodes the keys, the last one stores results.
        auto run_local = [&](int64_t k_first, int64_t k_last, bool first, bool last)
        {
            std::ostringstream key;
            key << "bitonic_local|" << int(keys.scalar_type()) << descending << first << last << idx64;
            auto make = [&]()
            {
                std::ostringstream s;
                int b = 0;
                s << "struct Params { R: u32, N: u32, n: u32, LB: u32, k_first: u32, k_last: u32, nblocks: u32, off_k: u32,\n"
                     "                off_v: u32, off_i: u32, _p0: u32, _p1: u32, };\n";
                if (!(first && last))
                    s << "@group(0) @binding(" << b++ << ") var<storage, read_write> be: array<" << E << ">;\n";
                if (first || last)
                    s << "@group(0) @binding(" << b++ << ") var<storage, read> bk: array<u32>;\n";
                if (last)
                {
                    s << "@group(0) @binding(" << b++ << ") var<storage, read_write> bv: array<u32>;\n";
                    s << "@group(0) @binding(" << b++ << ") var<storage, read_write> bi: array<u32>;\n";
                }
                s << "@group(0) @binding(" << b << ") var<uniform> P: Params;\n" << gt;
                const char *flip = descending ? "~" : "";
                if (first)
                {
                    s << "fn encode(r: u32, i: u32) -> " << E << " {\n"
                      << "    if (i >= P.n) { return " << E << (wide ? "(0xffffffffu, 0xffffffffu, i, 0u)" : "(0xffffffffu, i)") << "; }\n"
                      << "    let e = r * P.n + i;\n";
                    if (wide)
                        s << "    let lo = bk[P.off_k * 2u + 2u * e];\n    let hi = bk[P.off_k * 2u + 2u * e + 1u] ^ 0x80000000u;\n"
                          << "    return vec4<u32>(" << flip << "hi, " << flip << "lo, i, 0u);\n}\n";
                    else if (keys.scalar_type() == at::kInt)
                        s << "    return vec2<u32>(" << flip << "(bk[P.off_k + e] ^ 0x80000000u), i);\n}\n";
                    else
                        s << "    var x = bk[P.off_k + e];\n"
                             "    if (x == 0x80000000u) { x = 0u; }\n"
                             "    x = select(x | 0x80000000u, ~x, x >= 0x80000000u);\n"
                             "    if ((bk[P.off_k + e] & 0x7fffffffu) > 0x7f800000u) { x = 0xffffffffu; }\n"
                          << "    return vec2<u32>(" << flip << "x, i);\n}\n";
                }
                s << "var<workgroup> S: array<" << E << ", " << kBlock << ">;\n"
                  << "@compute @workgroup_size(" << kWG << ")\n"
                  << "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,\n"
                     "        @builtin(num_workgroups) nwg: vec3<u32>) {\n"
                     "    let blk = wid.x + wid.y * nwg.x;\n"
                     "    if (blk >= P.nblocks) { return; }\n"
                     "    let bpr = P.N / P.LB;\n"
                     "    let r = blk / bpr;\n    let b0 = (blk % bpr) * P.LB;\n"
                  << "    for (var e = lid.x; e < P.LB; e += " << kWG << "u) { S[e] = " << (first ? "encode(r, b0 + e)" : "be[r * P.N + b0 + e]") << "; }\n"
                  << "    workgroupBarrier();\n"
                     "    for (var k = P.k_first; k <= P.k_last; k = k << 1u) {\n"
                     "        for (var j = min(k >> 1u, P.LB >> 1u); j > 0u; j = j >> 1u) {\n"
                  << "            for (var t = lid.x; t < P.LB / 2u; t += " << kWG << "u) {\n"
                  << "                let l = (t / j) * 2u * j + (t % j);\n"
                     "                let h = l + j;\n"
                     "                let a = S[l];\n                let b = S[h];\n"
                     // (all elements differ, so "not greater" is "less")
                     "                if (gt(a, b) == (((b0 + l) & k) == 0u)) { S[l] = b; S[h] = a; }\n"
                     "            }\n"
                     "            workgroupBarrier();\n"
                     "        }\n"
                     "    }\n"
                  << "    for (var e = lid.x; e < P.LB; e += " << kWG << "u) {\n";
                if (last)
                {
                    s << "        let i = b0 + e;\n        if (i >= P.n) { break; }\n"
                      << "        let pos = S[e]." << (wide ? "z" : "y") << ";\n        let o = r * P.n + i;\n        let k = r * P.n + pos;\n";
                    if (wide)
                        s << "        bv[(P.off_v + o) * 2u] = bk[(P.off_k + k) * 2u];\n        bv[(P.off_v + o) * 2u + 1u] = bk[(P.off_k + k) * 2u + 1u];\n";
                    else
                        s << "        bv[P.off_v + o] = bk[P.off_k + k];\n";
                    if (idx64)
                        s << "        bi[(P.off_i + o) * 2u] = pos;\n        bi[(P.off_i + o) * 2u + 1u] = 0u;\n";
                    else
                        s << "        bi[P.off_i + o] = pos;\n";
                }
                else
                    s << "        be[r * P.N + b0 + e] = S[e];\n";
                s << "    }\n}\n";
                return s.str();
            };
            const auto &pipeline = core::get_pipeline(key.str(), make, "sort_local");
            std::vector<core::BufferBinding> bufs;
            uint32_t off_k = 0, off_v = 0, off_i = 0;
            auto bind = [&](const at::Tensor &t, uint32_t &off)
            {
                const auto w = core::window_of(t);
                bufs.push_back(w.binding);
                off = w.offset;
            };
            uint32_t none = 0;
            if (!(first && last))
                bind(elems, none);
            if (first || last)
                bind(keys, off_k);
            if (last)
            {
                bind(values, off_v);
                bind(indices, off_i);
            }
            const uint32_t nblocks = static_cast<uint32_t>(R * (N / LB));
            const uint32_t maxd = core::Context::get().limits().maxComputeWorkgroupsPerDimension;
            core::Grid grid;
            grid.x = std::min(nblocks, maxd);
            grid.y = (nblocks + grid.x - 1) / grid.x;
            core::Params p;
            p.u32(static_cast<uint32_t>(R)).u32(static_cast<uint32_t>(N)).u32(static_cast<uint32_t>(n)).u32(static_cast<uint32_t>(LB));
            p.u32(static_cast<uint32_t>(k_first)).u32(static_cast<uint32_t>(k_last)).u32(nblocks).u32(off_k);
            p.u32(off_v).u32(off_i).u32(0).u32(0);
            core::launch(pipeline, bufs, p.data(), p.size(), grid);
        };

        // `stages` consecutive strides (j, j / 2, ...) of merge size k in one
        // dispatch: each thread runs them on 2^stages elements in registers.
        auto run_global = [&](int64_t k, int64_t j, int stages)
        {
            const int M = 1 << stages;
            std::ostringstream key;
            key << "bitonic_global|" << wide << stages;
            auto make = [&]()
            {
                std::ostringstream s;
                s << "struct Params { R: u32, N: u32, k: u32, step: u32, row_stride: u32, per_row: u32, _p0: u32, _p1: u32, };\n"
                  << "@group(0) @binding(0) var<storage, read_write> be: array<" << E << ">;\n"
                  << "@group(0) @binding(1) var<uniform> P: Params;\n"
                  << gt
                  << "@compute @workgroup_size(" << kWG << ")\n"
                     "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                     "    let t = gid.x + gid.y * P.row_stride;\n"
                     "    if (t >= P.R * P.per_row) { return; }\n"
                     "    let tt = t % P.per_row;\n"
                  << "    let l = (tt / P.step) * P.step * " << M << "u + tt % P.step;\n"
                     "    let base = (t / P.per_row) * P.N + l;\n"
                     "    let up = (l & P.k) == 0u;\n";
                for (int i = 0; i < M; ++i)
                    s << "    var x" << i << " = be[base + " << i << "u * P.step];\n";
                for (int d = M / 2; d > 0; d /= 2)
                    for (int i = 0; i < M; ++i)
                        if (!(i & d))
                            s << "    { let a = x" << i << "; let b = x" << i + d << "; let sw = gt(a, b) == up; x" << i
                              << " = select(a, b, sw); x" << i + d << " = select(b, a, sw); }\n";
                for (int i = 0; i < M; ++i)
                    s << "    be[base + " << i << "u * P.step] = x" << i << ";\n";
                s << "}\n";
                return s.str();
            };
            const auto &pipeline = core::get_pipeline(key.str(), make, "sort_global");
            const uint32_t per_row = static_cast<uint32_t>(N / M);
            const auto grid = core::grid_1d(static_cast<uint64_t>(R) * per_row, kWG);
            core::Params p;
            p.u32(static_cast<uint32_t>(R)).u32(static_cast<uint32_t>(N)).u32(static_cast<uint32_t>(k));
            p.u32(static_cast<uint32_t>(j >> (stages - 1))).u32(grid.row_stride).u32(per_row).u32(0).u32(0);
            core::launch(pipeline, {core::window_of(elems).binding}, p.data(), p.size(), grid);
        };

        run_local(2, LB, true, N == LB);
        for (int64_t k = 2 * LB; k <= N; k <<= 1)
        {
            int left = 0;
            for (int64_t j = k / 2; j >= LB; j >>= 1)
                ++left;
            const int most = wide ? 3 : 4;
            for (int64_t j = k / 2; left > 0;)
            {
                const int stages = (left + (left + most - 1) / most - 1) / ((left + most - 1) / most); // balanced
                run_global(k, j, stages);
                j >>= stages;
                left -= stages;
            }
            run_local(k, k, false, k == N);
        }
    }

    void run_searchsorted(const at::Tensor &seq, const at::Tensor &values, const at::Tensor &out, bool right)
    {
        TORCH_INTERNAL_ASSERT(seq.dim() == 2 && values.dim() == 2 && out.dim() == 2);
        TORCH_INTERNAL_ASSERT(seq.is_contiguous() && values.is_contiguous() && out.is_contiguous());
        const int64_t R = values.size(0), m = values.size(1), n = seq.size(1);
        if (R == 0 || m == 0)
            return;
        const bool shared_seq = seq.size(0) == 1 && R != 1;
        const CT ct = wgsl::compute_type(seq.scalar_type());
        TORCH_INTERNAL_ASSERT(seq.scalar_type() == values.scalar_type());
        std::ostringstream key;
        key << "searchsorted|" << int(seq.scalar_type()) << int(out.scalar_type()) << right;
        auto make_source = [&]()
        {
            std::ostringstream s;
            s << wgsl::prelude() << math_wgsl() << key_ops(ct);
            s << "struct Params { R: u32, m: u32, n: u32, seq_row: u32, row_stride: u32, off_s: u32, off_v: u32, off_o: u32, };\n"
              << "@group(0) @binding(0) var<storage, read> bs: array<u32>;\n"
              << "@group(0) @binding(1) var<storage, read> bv: array<u32>;\n"
              << "@group(0) @binding(2) var<storage, read_write> bo: array<u32>;\n"
              << "@group(0) @binding(3) var<uniform> P: Params;\n";
            s << wgsl::load_fn("lds", "bs", seq.scalar_type(), false) << wgsl::load_fn("ldv", "bv", values.scalar_type(), false);
            s << wgsl::store_fn("sto", "bo", out.scalar_type());
            s << "@compute @workgroup_size(" << kWG << ")\n"
              << "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
              << "    let t = gid.x + gid.y * P.row_stride;\n"
              << "    if (t >= P.R * P.m) { return; }\n"
              << "    let r = t / P.m;\n"
              << "    let v = ldv(P.off_v + t);\n"
              << "    let base = P.off_s + r * P.seq_row;\n"
              << "    var lo = 0u;\n    var hi = P.n;\n"
              << "    while (lo < hi) {\n"
              << "        let mid = (lo + hi) / 2u;\n"
              << "        let x = lds(base + mid);\n"
              // left: first index with x >= v (i.e. move right while x < v)
              << (right ? "        if (!key_lt(v, x)) { lo = mid + 1u; } else { hi = mid; }\n"
                        : "        if (key_lt(x, v)) { lo = mid + 1u; } else { hi = mid; }\n")
              << "    }\n"
              << "    sto(P.off_o + t, " << wgsl::convert("i32(lo)", CT::I32, wgsl::compute_type(out.scalar_type())) << ");\n"
              << "}\n";
            return s.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make_source, "searchsorted");
        auto grid = core::grid_1d(static_cast<uint64_t>(R * m), kWG);
        core::Params p;
        p.u32(checked_u32(R, "rows")).u32(checked_u32(m, "size")).u32(checked_u32(n, "size"));
        p.u32(shared_seq ? 0u : checked_u32(n, "size")).u32(grid.row_stride);
        const auto ws = core::window_of(seq), wv = core::window_of(values), wo = core::window_of(out);
        p.u32(ws.offset).u32(wv.offset);
        p.u32(wo.offset);
        core::launch(pipeline, {ws.binding, wv.binding, wo.binding}, p.data(), p.size(), grid);
    }
}
