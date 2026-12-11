#include "kernels/index.h"

#include "core/allocator.h"
#include "core/binding_set.h"
#include "core/context.h"
#include "core/kernel.h"
#include "core/stream.h"
#include "kernels/iter_layout.h"
#include "kernels/math.h"

#include <c10/util/Exception.h>

#include <sstream>
#include <vector>

namespace torch_webgpu::kernels
{
    namespace
    {
        constexpr uint32_t kWG = 256;

        // Lane bits (already shifted down and masked) <-> compute value.
        std::string lane_decode(c10::ScalarType t, const std::string &b)
        {
            switch (t)
            {
            case c10::kFloat:
                return "bitcast<f32>(" + b + ")";
            case c10::kHalf:
                return "unpack2x16float(" + b + ")[0]";
            case c10::kBFloat16:
                return "bitcast<f32>(" + b + " << 16u)";
            case c10::kInt:
                return "bitcast<i32>(" + b + ")";
            case c10::kShort:
                return "(bitcast<i32>(" + b + " << 16u) >> 16u)";
            case c10::kChar:
                return "(bitcast<i32>(" + b + " << 24u) >> 24u)";
            case c10::kByte:
                return "i32(" + b + ")";
            case c10::kBool:
                return "(" + b + " != 0u)";
            default:
                TORCH_CHECK(false, "torch_webgpu: unsupported dtype for atomic update: ", t);
            }
        }
        std::string lane_encode(c10::ScalarType t, const std::string &v)
        {
            switch (t)
            {
            case c10::kFloat:
            case c10::kInt:
            case c10::kShort:
            case c10::kChar:
            case c10::kByte:
                return "bitcast<u32>(" + v + ")";
            case c10::kHalf:
                return "f32_to_f16_bits(" + v + ")";
            case c10::kBFloat16:
                return "f32_to_bf16_bits(" + v + ")";
            case c10::kBool:
                return "select(0u, 1u, " + v + ")";
            default:
                TORCH_CHECK(false, "torch_webgpu: unsupported dtype for atomic update: ", t);
            }
        }

        std::string combine_expr(ScatterMode mode, wgsl::CT ct)
        {
            using wgsl::CT;
            switch (mode)
            {
            case ScatterMode::Add:
                return ct == CT::Bool ? "cur || v" : "cur + v";
            case ScatterMode::Mul:
                return ct == CT::Bool ? "cur && v" : "cur * v";
            case ScatterMode::Max:
                return ct == CT::Bool ? "cur || v" : ct == CT::F32 ? "max_nan(cur, v)"
                                                                     : "max(cur, v)";
            case ScatterMode::Min:
                return ct == CT::Bool ? "cur && v" : ct == CT::F32 ? "min_nan(cur, v)"
                                                                     : "min(cur, v)";
            default:
                return "v";
            }
        }

        // Atomic read-modify-write of element i via compare-exchange on the
        // containing 32-bit word (works for every dtype up to 4 bytes).
        std::string rmw_fn(const std::string &var, c10::ScalarType t, ScatterMode mode)
        {
            const auto ct = wgsl::compute_type(t);
            const char *T = wgsl::type_name(ct);
            const size_t es = c10::elementSize(t);
            std::ostringstream s;
            s << "fn rmw0(i: u32, v: " << T << ") {\n";
            if (t == c10::kInt && mode == ScatterMode::Add)
            {
                s << "    atomicAdd(&" << var << "[i], bitcast<u32>(v));\n}\n";
                return s.str();
            }
            if (t == c10::kLong && mode == ScatterMode::Add)
            {
                // 64-bit add from two 32-bit atomics: the high word receives
                // the high part plus one carry per low-word wraparound, which
                // sums exactly regardless of interleaving.
                s << "    let lo_old = atomicAdd(&" << var << "[2u * i], v.x);\n"
                  << "    let carry = select(0u, 1u, lo_old + v.x < lo_old);\n"
                  << "    atomicAdd(&" << var << "[2u * i + 1u], v.y + carry);\n}\n";
                return s.str();
            }
            TORCH_CHECK(es <= 4, "torch_webgpu: atomic ", int(mode), " is not supported for ", t);
            if (es == 4)
                s << "    let w = i;\n    let sh = 0u;\n    let mask = 0xffffffffu;\n";
            else if (es == 2)
                s << "    let w = i >> 1u;\n    let sh = (i & 1u) * 16u;\n    let mask = 0xffffu;\n";
            else
                s << "    let w = i >> 2u;\n    let sh = (i & 3u) * 8u;\n    let mask = 0xffu;\n";
            s << "    loop {\n"
              << "        let old = atomicLoad(&" << var << "[w]);\n"
              << "        let cur = " << lane_decode(t, "((old >> sh) & mask)") << ";\n"
              << "        let nv = " << combine_expr(mode, ct) << ";\n"
              << "        let nb = (old & ~(mask << sh)) | ((" << lane_encode(t, "nv") << " & mask) << sh);\n"
              << "        let r = atomicCompareExchangeWeak(&" << var << "[w], old, nb);\n"
              << "        if (r.exchanged) { break; }\n"
              << "    }\n}\n";
            return s.str();
        }

        void launch_index(at::TensorIteratorBase &iter, at::IntArrayRef sizes, at::IntArrayRef strides, bool scatter,
                          ScatterMode mode, bool wrap, const std::vector<int64_t> &extent,
                          const std::vector<int64_t> &shift, int64_t lo, int64_t hi)
        {
            const int nidx = iter.ntensors() - 2;
            TORCH_CHECK(nidx >= 0 && nidx <= 16, "torch_webgpu: too many index tensors");
            TORCH_INTERNAL_ASSERT(static_cast<int>(sizes.size()) == nidx && static_cast<int>(strides.size()) == nidx);
            const bool rmw = scatter && mode != ScatterMode::Assign;
            IterLayout L = IterLayout::build(iter, {}, rmw, {}, extent, shift);
            // The error flag is only bound when there are indices to check:
            // "auto" layouts drop bindings the shader never touches.
            int flag_b = -1;
            if (nidx > 0)
            {
                const auto &flag = core::Stream::get().index_error_flag();
                flag_b = static_cast<int>(L.bindings.size());
                L.bindings.push_back({flag.Get(), flag, true, true});
            }
            L.extra_words = 2 * nidx + 2; // sizes, strides, then the chunk [lo, hi) of index dim 0

            const auto t0 = L.ops[0].dtype, t1 = L.ops[1].dtype;
            if (!rmw)
            {
                TORCH_CHECK(c10::elementSize(t0) == c10::elementSize(t1),
                            "torch_webgpu: index kernel expects matching element sizes");
            }
            else
            {
                TORCH_CHECK(wgsl::is_compute_dtype(t0) && (c10::elementSize(t0) <= 4 || (t0 == c10::kLong && mode == ScatterMode::Add)),
                            "torch_webgpu: accumulating index kernels support dtypes up to 32 bits (and int64 add), got ", t0);
            }

            std::string key = "idx|";
            key += scatter ? 's' : 'g';
            key += char('0' + int(mode));
            key += std::to_string(nidx);
            key += wrap ? 'w' : '-';
            key += '|';
            L.write_key(key);

            auto make_source = [&]()
            {
                std::ostringstream s;
                s << wgsl::prelude() << math_wgsl() << L.declarations();
                const size_t es0 = c10::elementSize(t0), es1 = c10::elementSize(t1);
                if (!scatter)
                {
                    s << wgsl::raw_store_fn("st0", L.buffer_var(0), es0);
                    s << wgsl::raw_load_fn("ld1", L.buffer_var(1), es1, L.atomic(1));
                }
                else if (!rmw)
                {
                    s << wgsl::raw_store_fn("st0", L.buffer_var(0), es0);
                    s << wgsl::raw_load_fn("ld1", L.buffer_var(1), es1, L.atomic(1));
                }
                else
                {
                    s << rmw_fn(L.buffer_var(0), t0, mode);
                    s << wgsl::load_fn("ld1", L.buffer_var(1), t1, L.atomic(1));
                }
                for (int j = 0; j < nidx; ++j)
                {
                    int k = 2 + j;
                    TORCH_CHECK(at::isIntegralType(L.ops[k].dtype, false), "torch_webgpu: index tensors must be integral");
                    s << wgsl::load_fn("ld" + std::to_string(k), L.buffer_var(k), L.ops[k].dtype, L.atomic(k));
                }
                s << "@compute @workgroup_size(" << kWG << ")\n"
                  << "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                  << L.prologue()
                  << "    var ioff = 0u;\n";
                for (int j = 0; j < nidx; ++j)
                {
                    int k = 2 + j, js = nidx + j;
                    const bool long_idx = L.ops[k].dtype == c10::kLong;
                s << "    {\n";
                if (long_idx)
                    // int64 index: out of bounds unless it fits in int32.
                    s << "        let w = ld" << k << "(o" << k << ");\n"
                      << "        var v = i64_to_i32(w);\n"
                      << "        if (!i64_eq(w, i64_from_i32(v))) { atomicOr(&buf" << flag_b << "[0], 1u); return; }\n";
                else
                    s << "        var v = ld" << k << "(o" << k << ");\n";
                s
                      << "        let sz = i32(P.extra[" << j / 4 << "][" << j % 4 << "]);\n"
                      << (wrap ? "        if (v < 0) { v = v + sz; }\n" : "")
                      << "        if (v < 0 || v >= sz) { atomicOr(&buf" << flag_b << "[0], 1u); return; }\n";
                if (j == 0)
                {
                    // Index chunk: positions outside [lo, hi) are handled by
                    // another dispatch, whose window starts at row lo.
                    const int jl = 2 * nidx, jh = 2 * nidx + 1;
                    s << "        let lo = i32(P.extra[" << jl / 4 << "][" << jl % 4 << "]);\n"
                      << "        if (v < lo || v >= i32(P.extra[" << jh / 4 << "][" << jh % 4 << "])) { return; }\n"
                      << "        v = v - lo;\n";
                }
                s << "        ioff += u32(v) * P.extra[" << js / 4 << "][" << js % 4 << "];\n"
                  << "    }\n";
                }
                if (!scatter)
                    s << "    st0(o0, ld1(o1 + ioff));\n";
                else if (!rmw)
                    s << "    st0(o0 + ioff, ld1(o1));\n";
                else
                    s << "    rmw0(o0 + ioff, "
                      << wgsl::convert("ld1(o1)", wgsl::compute_type(t1), wgsl::compute_type(t0)) << ");\n";
                s << "}\n";
                return s.str();
            };

            const auto &pipeline = core::get_pipeline(key, make_source, scatter ? "index_scatter" : "index_gather");
            auto grid = core::grid_1d(L.numel, kWG);
            std::vector<uint32_t> extra;
            for (auto v : sizes)
                extra.push_back(checked_u32(v, "index size"));
            for (auto v : strides)
                extra.push_back(checked_u32(v, "index stride"));
            extra.push_back(checked_u32(lo, "index chunk"));
            extra.push_back(checked_u32(hi, "index chunk"));
            core::Params p;
            L.fill_params(p, grid.row_stride, extra);
            core::launch(pipeline, L.buffers(), p.data(), p.size(), grid);
        }

        void run(at::TensorIteratorBase &iter, at::IntArrayRef sizes, at::IntArrayRef strides, bool scatter, ScatterMode mode,
                 bool wrap)
        {
            if (iter.numel() == 0)
                return;
            // The indexed operand (gather source / scatter destination) is
            // restrided to 0 in the indexed dims: its bound range must also
            // span every position an index can reach.
            const int indexed = scatter ? 0 : 1;
            const int64_t esize = static_cast<int64_t>(c10::elementSize(iter.dtype(indexed)));
            int64_t rest = 0; // reach of index dims 1.. (bytes)
            for (size_t j = 1; j < sizes.size(); ++j)
                rest += std::max<int64_t>(sizes[j] - 1, 0) * strides[j] * esize;
            const int64_t n0 = sizes.empty() ? 1 : sizes[0];
            const int64_t row = sizes.empty() ? 0 : strides[0] * esize;
            std::vector<int64_t> extent(iter.ntensors(), 0), shift(iter.ntensors(), 0);
            auto run_chunk = [&](int64_t lo, int64_t hi)
            {
                extent[indexed] = (hi - lo - 1) * row + rest;
                shift[indexed] = lo * row;
                for_each_fitting(
                    iter, [&](at::TensorIteratorBase &sub)
                    { launch_index(sub, sizes, strides, scatter, mode, wrap, extent, shift, lo, hi); },
                    extent);
            };
            extent[indexed] = (n0 - 1) * row + rest;
            const uint64_t limit = core::Context::get().limits().maxStorageBufferBindingSize;
            if (sizes.empty() || max_binding_window(iter, extent) <= limit)
                return run_chunk(0, n0);
            // The indexed operand is too large to bind whole (indices are data
            // dependent): process it in chunks of rows of the first index dim.
            extent[indexed] = 0;
            const uint64_t base = max_binding_window(iter, extent) + rest + 2 * 256;
            TORCH_CHECK(row > 0 && base + row <= limit, "torch_webgpu: an indexed tensor slice exceeds this device's maxStorageBufferBindingSize (",
                        limit, " bytes)");
            const int64_t rows = std::max<int64_t>(1, static_cast<int64_t>((limit - base) / row));
            for (int64_t lo = 0; lo < n0; lo += rows)
                run_chunk(lo, std::min(n0, lo + rows));
        }
    }

    void run_gather(at::TensorIteratorBase &iter, at::IntArrayRef sizes, at::IntArrayRef strides, bool wrap_negative)
    {
        run(iter, sizes, strides, false, ScatterMode::Assign, wrap_negative);
    }

    void run_scatter(at::TensorIteratorBase &iter, at::IntArrayRef sizes, at::IntArrayRef strides, ScatterMode mode,
                     bool wrap_negative)
    {
        run(iter, sizes, strides, true, mode, wrap_negative);
    }

    void run_nonzero(const at::Tensor &mask, const at::Tensor &positions, const at::Tensor &out, at::IntArrayRef sizes)
    {
        const int64_t n = mask.numel();
        const int nd = static_cast<int>(sizes.size());
        if (n == 0 || out.numel() == 0 || nd == 0)
            return;
        TORCH_INTERNAL_ASSERT(mask.is_contiguous() && positions.is_contiguous() && out.is_contiguous());
        TORCH_CHECK(nd <= 16, "torch_webgpu: nonzero supports at most 16 dims");
        std::ostringstream key;
        key << "nonzero|" << nd << int(mask.scalar_type()) << int(positions.scalar_type()) << int(out.scalar_type());
        auto make_source = [&]()
        {
            std::ostringstream s;
            s << wgsl::prelude();
            s << "struct Params { n: u32, row_stride: u32, nd: u32, _p: u32, off: vec4<u32>, sizes: array<vec4<u32>, 4>, };\n"
              << "@group(0) @binding(0) var<storage, read> bm: array<u32>;\n"
              << "@group(0) @binding(1) var<storage, read> bp: array<u32>;\n"
              << "@group(0) @binding(2) var<storage, read_write> bo: array<u32>;\n"
              << "@group(0) @binding(3) var<uniform> P: Params;\n";
            s << wgsl::load_fn("ld_m", "bm", mask.scalar_type(), false);
            s << wgsl::load_fn("ld_p", "bp", positions.scalar_type(), false);
            s << wgsl::store_fn("st_o", "bo", out.scalar_type());
            s << "@compute @workgroup_size(" << kWG << ")\n"
              << "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
              << "    let i = gid.x + gid.y * P.row_stride;\n"
              << "    if (i >= P.n) { return; }\n"
              << "    if (!" << wgsl::convert("ld_m(P.off[0] + i)", wgsl::compute_type(mask.scalar_type()), wgsl::CT::Bool) << ") { return; }\n"
              << "    let pos = u32(" << wgsl::convert("ld_p(P.off[1] + i)", wgsl::compute_type(positions.scalar_type()), wgsl::CT::I32) << " - 1);\n"
              << "    var rem = i;\n";
            for (int d = nd - 1; d >= 0; --d)
                s << "    { let sz = P.sizes[" << d / 4 << "][" << d % 4 << "]; st_o(P.off[2] + pos * " << nd << "u + "
                  << d << "u, " << wgsl::convert("i32(rem % sz)", wgsl::CT::I32, wgsl::compute_type(out.scalar_type()))
                  << "); rem = rem / sz; }\n";
            s << "}\n";
            return s.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make_source, "nonzero");
        auto grid = core::grid_1d(checked_u32(n, "numel"), kWG);
        core::Params p;
        p.u32(static_cast<uint32_t>(n)).u32(grid.row_stride).u32(nd).u32(0);
        const auto wm = core::window_of(mask), wp = core::window_of(positions), wo = core::window_of(out);
        p.u32(wm.offset).u32(wp.offset);
        p.u32(wo.offset).u32(0);
        for (int d = 0; d < 16; ++d)
            p.u32(d < nd ? checked_u32(sizes[d], "size") : 1u);
        core::launch(pipeline, {wm.binding, wp.binding, wo.binding}, p.data(),
                     p.size(), grid);
    }

    bool run_cat(const std::vector<at::Tensor> &inputs, int64_t dim, const at::Tensor &out)
    {
        const size_t J = inputs.size();
        const int64_t nd = out.dim();
        const size_t es = out.element_size();
        if (J < 2 || J > 8 || nd < 1 || nd > 4 || !out.is_contiguous() || out.numel() == 0 ||
            out.numel() > int64_t(UINT32_MAX) || (es != 1 && es != 2 && es != 4 && es != 8))
            return false;
        for (const auto &t : inputs)
            if (t.scalar_type() != out.scalar_type() || t.dim() != nd || t.numel() == 0)
                return false;
        const auto &limits = core::Context::get().limits();
        if (J + 1 > limits.maxStorageBuffersPerShaderStage)
            return false;
        const int pad = 4 - static_cast<int>(nd);
        const int D = static_cast<int>(dim) + pad;

        core::BindingSet bs;
        const int out_r = bs.add(out, true);
        std::vector<int> in_r;
        for (const auto &t : inputs)
            in_r.push_back(bs.add(t));
        bs.finalize();
        for (int r : in_r)
            if (bs.binding(r) == bs.binding(out_r))
                return false; // (an input aliasing the output: per-input copies)
        const auto &binds = bs.bindings();

        std::ostringstream key;
        key << "cat|" << es << '|' << J << '|' << D << '|' << bs.binding(out_r);
        for (int r : in_r)
            key << ',' << bs.binding(r);
        key << '|' << binds.size();
        auto make_source = [&]()
        {
            std::ostringstream s;
            s << wgsl::prelude();
            s << "struct Params {\n"
                 "  n: u32, row_stride: u32, out_off: u32, _p: u32,\n"
                 "  sizes: vec4<u32>,\n"
                 "  ends: array<vec4<u32>, 2>,\n"
                 "  offs: array<vec4<u32>, 2>,\n"
                 "  strides: array<vec4<u32>, 8>,\n"
                 "};\n";
            for (size_t i = 0; i < binds.size(); ++i)
            {
                const bool o = static_cast<int>(i) == bs.binding(out_r);
                s << "@group(0) @binding(" << i << ") var<storage, " << (o ? "read_write" : "read") << "> buf" << i
                  << ": array<" << (o && es < 4 ? "atomic<u32>" : "u32") << ">;\n";
            }
            s << "@group(0) @binding(" << binds.size() << ") var<uniform> P: Params;\n";
            for (size_t j = 0; j < J; ++j)
                s << wgsl::raw_load_fn("ld" + std::to_string(j), "buf" + std::to_string(bs.binding(in_r[j])), es, false);
            s << wgsl::raw_store_fn("st_o", "buf" + std::to_string(bs.binding(out_r)), es);
            s << "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                 "    let i = gid.x + gid.y * P.row_stride;\n"
                 "    if (i >= P.n) { return; }\n"
                 "    var r = i;\n"
                 "    var idx = vec4<u32>(0u);\n"
                 "    idx.w = r % P.sizes.w; r = r / P.sizes.w;\n"
                 "    idx.z = r % P.sizes.z; r = r / P.sizes.z;\n"
                 "    idx.y = r % P.sizes.y; idx.x = r / P.sizes.y;\n"
                 "    let c = idx[" << D << "];\n";
            for (size_t j = 0; j < J; ++j)
            {
                const std::string end = "P.ends[" + std::to_string(j / 4) + "][" + std::to_string(j % 4) + "]";
                const std::string lo = j == 0 ? "0u" : "P.ends[" + std::to_string((j - 1) / 4) + "][" + std::to_string((j - 1) % 4) + "]";
                s << "    " << (j ? "else " : "") << (j + 1 < J ? "if (c < " + end + ") " : "") << "{\n"
                  << "        var k = idx;\n        k[" << D << "] = c - " << lo << ";\n"
                  << "        st_o(P.out_off + i, ld" << j << "(P.offs[" << j / 4 << "][" << j % 4 << "] + dot(k, P.strides[" << j
                  << "])));\n    }\n";
            }
            s << "}\n";
            return s.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make_source, "cat");
        auto grid = core::grid_1d(static_cast<uint64_t>(out.numel()), 256);
        core::Params p;
        p.u32(static_cast<uint32_t>(out.numel())).u32(grid.row_stride).u32(bs.offset(out_r)).u32(0);
        for (int d = 0; d < 4; ++d)
            p.u32(d < pad ? 1u : checked_u32(out.size(d - pad), "size"));
        int64_t end = 0;
        for (size_t j = 0; j < 8; ++j)
        {
            if (j < J)
                end += inputs[j].size(dim);
            p.u32(j < J ? checked_u32(end, "cat size") : 0u);
        }
        for (size_t j = 0; j < 8; ++j)
            p.u32(j < J ? bs.offset(in_r[j]) : 0u);
        for (size_t j = 0; j < 8; ++j)
            for (int d = 0; d < 4; ++d)
                p.u32(j < J && d >= pad ? checked_u32(inputs[j].stride(d - pad), "stride") : 0u);
        core::launch(pipeline, bs.buffers(), p.data(), p.size(), grid);
        return true;
    }
}
