#include "kernels/attention.h"

#include "core/binding_set.h"
#include "core/context.h"
#include "core/kernel.h"
#include "kernels/iter_layout.h"
#include "kernels/math.h"
#include "kernels/wgsl.h"

#include <cstring>
#include <sstream>

namespace torch_webgpu::kernels
{
    namespace
    {
    // Query rows and keys of a flash attention tile: multiples of 16, at
    // most 64. The 16 x 16 threads (tx, ty) of a workgroup each own a
    // register micro-tile: rows / 16 query rows (from ty * rows / 16) x
    // keys / 16 scores (from tx * keys / 16).
    struct FlashTile
    {
        int64_t rows, keys;
    };

    // `text` repeated for $ = 0 .. n - 1.
    std::string rep(int64_t n, const std::string &text)
    {
        std::string out;
        for (int64_t i = 0; i < n; ++i)
            for (char c : text)
                out += c == '$' ? std::to_string(i) : std::string(1, c);
        return out;
    }
    // f32 / vec2<f32> / vec4<f32> (or another element type).
    std::string vec_type(int64_t n, const std::string &t = "f32")
    {
        return n == 1 ? t : "vec" + std::to_string(n) + "<" + t + ">";
    }
    std::string comp(const std::string &v, int64_t n, int64_t i)
    {
        return n == 1 ? v : v + "." + "xyzw"[i];
    }
    // The n lanes (1, 2 or 4) of the vec4 array `arr` from element
    // `base` * 4 + `lane` * n on: lanes narrower than a quad take their part.
    std::string quad_part(const std::string &arr, const std::string &base, const std::string &lane, int64_t n)
    {
        if (n == 4)
            return arr + "[" + base + " + " + lane + "]";
        const std::string v = arr + "[" + base + " + " + lane + " / " + std::to_string(4 / n) + "u]";
        if (n == 1)
            return v + "[" + lane + " % 4u]";
        return "select(" + v + ".xy, " + v + ".zw, (" + lane + " & 1u) == 1u)";
    }

    // fn name(i) -> f32: element i of a storage buffer of dtype t.
    void emit_loader(std::ostream &s, const std::string &name, const std::string &buf, c10::ScalarType t)
    {
        s << wgsl::load_fn("raw_" + name, buf, t, false);
        s << "fn " << name << "(i: u32) -> f32 { return " << wgsl::convert("raw_" + name + "(i)", wgsl::compute_type(t), CT::F32) << "; }\n";
    }
    // fn rows_n(base, r, d, lim): elements d of rows r .. r + 3 (zero from row
    // `lim` on) of the matrix read by ld<n> with strides P.s<n>. Branch-free
    // (clamped indices), so that the four loads overlap.
    void emit_row_quads(std::ostream &s, const std::string &n)
    {
        s << "fn rows_" << n << "(base: u32, r: u32, d: u32, lim: u32) -> vec4<f32> {\n"
          << "    let l = lim - 1u;\n    let c = base + d * P.s" << n << "[3];\n    let s = P.s" << n << "[2];\n"
          << "    let x = vec4<f32>(ld" << n << "(c + min(r, l) * s), ld" << n << "(c + min(r + 1u, l) * s), ld" << n
          << "(c + min(r + 2u, l) * s), ld" << n << "(c + min(r + 3u, l) * s));\n"
          << "    return select(vec4<f32>(0.0), x, vec4<bool>(r < lim, r + 1u < lim, r + 2u < lim, r + 3u < lim));\n}\n";
    }

    void run_attention_tiled(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &bias,
                             bool causal, double scale, const at::Tensor &out, const at::Tensor &lse, FlashTile tile)
    {
        const int64_t B = q.size(0), Hq = q.size(1), Lq = q.size(2), D = q.size(3);
        const int64_t Hk = k.size(1), Lk = k.size(2), Dv = v.size(3);
        const int64_t R = tile.rows, C = tile.keys;
        const bool has_bias = bias.defined();

        core::BindingSet bs;
        const int out_r = bs.add(out, true, wgsl::is_subword(out.scalar_type()));
        const int lse_r = bs.add(lse, true);
        const int q_r = bs.add(q), k_r = bs.add(k), v_r = bs.add(v);
        const int b_r = has_bias ? bs.add(bias) : -1;
        bs.finalize();
        auto bind = [&](int r) { return "buf" + std::to_string(bs.binding(r)); };

        std::ostringstream key;
        key << "attn|" << D << ',' << Dv << ',' << R << ',' << C << '|' << int(q.scalar_type()) << int(k.scalar_type())
            << int(v.scalar_type()) << int(out.scalar_type()) << (has_bias ? int(bias.scalar_type()) : -1) << '|'
            << bs.binding(out_r) << bs.binding(lse_r) << bs.binding(q_r) << bs.binding(k_r) << bs.binding(v_r)
            << (has_bias ? bs.binding(b_r) : -1) << bs.bindings().size();
        auto make = [&]()
        {
            const int64_t MR = R / 16, MC = C / 16; // rows, keys per thread
            const int64_t VQ = (Dv + 3) / 4;        // V quads per key
            // Output dims per thread: MG vectors of MV.
            const int64_t MV = VQ <= 4 ? 1 : VQ <= 8 ? 2 : 4, MG = MV < 4 ? 1 : (VQ + 15) / 16;
            const int64_t NK = (D * C / 4 + 255) / 256, NV = (C * VQ + 255) / 256; // prefetched quads per thread
            const std::string TR = vec_type(MR), TV = vec_type(MV), BR = vec_type(MR, "bool");
            std::ostringstream s;
            s << wgsl::prelude() << math_wgsl();
            s << "struct Params {\n"
                 "  B: u32, Hq: u32, Hk: u32, Lq: u32,\n"
                 "  Lk: u32, causal: u32, _p0: u32, _p1: u32,\n"
                 "  sq: vec4<u32>, sk: vec4<u32>, sv: vec4<u32>, so: vec4<u32>, sb: vec4<u32>,\n"
                 "  offs: vec4<u32>, offs2: vec4<u32>,\n"
                 "  scale: f32, _f0: u32, _f1: u32, _f2: u32,\n"
                 "};\n";
            const auto &bb = bs.bindings();
            for (size_t i = 0; i < bb.size(); ++i)
                s << "@group(0) @binding(" << i << ") var<storage, " << (bb[i].written ? "read_write" : "read") << "> buf" << i
                  << ": array<" << (bb[i].atomic ? "atomic<u32>" : "u32") << ">;\n";
            s << "@group(0) @binding(" << bb.size() << ") var<uniform> P: Params;\n";
            emit_loader(s, "ldq", bind(q_r), q.scalar_type());
            emit_loader(s, "ldk", bind(k_r), k.scalar_type());
            emit_loader(s, "ldv", bind(v_r), v.scalar_type());
            if (has_bias)
                emit_loader(s, "ldb", bind(b_r), bias.scalar_type());
            s << wgsl::store_fn("raw_sto", bind(out_r), out.scalar_type());
            s << wgsl::store_fn("raw_stl", bind(lse_r), at::kFloat);
            emit_row_quads(s, "q");
            emit_row_quads(s, "k");
            // columns d .. d + 3 of row r (like emit_row_quads)
            s << "fn cols_v(base: u32, r: u32, d: u32, lim: u32) -> vec4<f32> {\n"
              << "    let c = base + min(r, lim - 1u) * P.sv[2];\n    let s = P.sv[3];\n    let l = " << Dv - 1 << "u;\n"
              << "    let x = vec4<f32>(ldv(c + d * s), ldv(c + min(d + 1u, l) * s), ldv(c + min(d + 2u, l) * s), ldv(c + min(d + 3u, l) * s));\n"
              << "    return select(vec4<f32>(0.0), x, vec4<bool>(true, d + 1u <= l, d + 2u <= l, d + 3u <= l) & vec4<bool>(r < lim));\n}\n";
            s << "const R: u32 = " << R << "u;\nconst C: u32 = " << C << "u;\nconst D: u32 = " << D << "u;\n"
              << "const RQ: u32 = " << R / 4 << "u;\nconst CQ: u32 = " << C / 4 << "u;\nconst VQ: u32 = " << VQ << "u;\n";
            s << "var<workgroup> Qs: array<vec4<f32>, " << R / 4 * D << ">;\n"               // [d][row quad]
              << "var<workgroup> KV: array<vec4<f32>, " << C / 4 * std::max(D, 4 * VQ) << ">;\n" // K [d][key quad], then V [key][dim quad]
              << "var<workgroup> Ps: array<" << TR << ", " << C * 16 << ">;\n"               // [key][ty]; also row reductions [tx][ty]
              << "var<workgroup> Odd: atomic<u32>;\n";                                       // last tile (+ 1) with inf / NaN values
            if (has_bias)
                s << "var<workgroup> Any: array<atomic<u32>, " << R << ">;\n"; // last tile (+ 1) with a visible key
            const std::string prefetch_k = rep(NK, "        {\n            let e = lid + $u * 256u;\n            let r = nt + e / D * 4u;\n"
                                                   "            if (e < D * CQ && r < kend) { kr$ = rows_k(kbase, r, e % D, kend); }\n        }\n");
            const std::string prefetch_v = rep(NV, "        {\n            let e = lid + $u * 256u;\n            let r = nt + e / VQ;\n"
                                                   "            if (e < C * VQ && r < kend) { vr$ = cols_v(vbase, r, e % VQ * 4u, kend); }\n        }\n");
            auto each_row = [&](auto &&f) { for (int64_t i = 0; i < MR; ++i) f(i); };

            s << "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) l3: vec3<u32>) {\n"
                 "    let lid = l3.x;\n    let ty = lid / 16u;\n    let tx = lid % 16u;\n"
                 "    let q0 = wid.x * R;\n    let h = wid.y;\n    let b = wid.z;\n"
                 "    let hk = h / (P.Hq / P.Hk);\n"
                 "    let qbase = P.offs[0] + b * P.sq[0] + h * P.sq[1];\n"
                 "    let kbase = P.offs[1] + b * P.sk[0] + hk * P.sk[1];\n"
                 "    let vbase = P.offs[2] + b * P.sv[0] + hk * P.sv[1];\n"
                 "    for (var e = lid; e < D * RQ; e += 256u) { Qs[e % D * RQ + e / D] = rows_q(qbase, q0 + e / D * 4u, e % D, P.Lq); }\n"
              << "    let row = q0 + ty * " << MR << "u;\n" // the thread's first query
              << "    let q_idx = " << vec_type(MR, "u32") << (MR == 1 ? "(row)" : MR == 2 ? "(row, row + 1u)" : "(row, row + 1u, row + 2u, row + 3u)") << ";\n"
              << "    let q_ok = q_idx < " << vec_type(MR, "u32") << "(P.Lq);\n"
              << "    var m = " << TR << "(0.0);\n    var lsum = " << TR << "(0.0);\n    var started = " << BR << "(false);\n";
            each_row([&](int64_t i) { s << rep(MG, "    var o" + std::to_string(i) + "_$ = " + TV + "(0.0);\n"); });
            s << // keys the block can see (top-left causal): up to its last row
                "    var kend = P.Lk;\n"
                "    if (P.causal != 0u) { kend = min(P.Lk, q0 + R); }\n"
                // K / V tiles are prefetched into registers one tile ahead,
                // so their global-memory latency overlaps the current tile's
                // arithmetic instead of stalling the workgroup.
              << rep(NK, "    var kr$ = vec4<f32>(0.0);\n") << rep(NV, "    var vr$ = vec4<f32>(0.0);\n")
              << "    {\n        let nt = 0u;\n" << prefetch_k << prefetch_v << "    }\n"
              << "    for (var kt = 0u; kt < kend; kt += C) {\n"
                 "        let nt = kt + C;\n        let stamp = kt / C + 1u;\n"
                 "        workgroupBarrier();\n"
              << rep(NK, "        {\n            let e = lid + $u * 256u;\n"
                         "            if (e < D * CQ) { KV[e % D * CQ + e / D] = select(vec4<f32>(0.0), kr$, kt + e / D * 4u < kend); }\n        }\n")
              << "        workgroupBarrier();\n"
              << prefetch_k
              // scores: one vector of the thread's rows per key
              << rep(MC, "        var sc$ = " + TR + "(0.0);\n")
              << "        for (var d = 0u; d < D; d++) {\n"
              << "            let qv = " << quad_part("Qs", "d * RQ", "ty", MR) << ";\n"
              << "            let kv = " << quad_part("KV", "d * CQ", "tx", MC) << ";\n";
            for (int64_t j = 0; j < MC; ++j)
                s << "            sc" << j << " += qv * " << comp("kv", MC, j) << ";\n";
            s << "        }\n"
                 // each thread's maximum over its visible keys, per row
              << "        var mx = " << TR << "(-0x1.fffffep+127f);\n";
            if (has_bias)
                s << "        var seen = " << BR << "(false);\n";
            for (int64_t j = 0; j < MC; ++j)
            {
                s << "        sc" << j << " = sc" << j << " * P.scale;\n"
                  << "        let kj" << j << " = kt + tx * " << MC << "u + " << j << "u;\n"
                  << "        var see" << j << " = q_ok & " << BR << "(kj" << j << " < P.Lk) & (" << BR << "(P.causal == 0u) | ("
                  << vec_type(MR, "u32") << "(kj" << j << ") <= q_idx));\n";
                if (has_bias)
                {
                    // A -inf bias masks the key (fully masked rows give 0, like
                    // _safe_softmax); tested on the loaded bits (fast-math safe).
                    each_row([&](int64_t i)
                             { s << "        if (" << comp("see" + std::to_string(j), MR, i) << ") {\n"
                                 << "            let bv = ldb(P.offs2[0] + b * P.sb[0] + h * P.sb[1] + (row + " << i << "u) * P.sb[2] + kj" << j << " * P.sb[3]);\n"
                                 << "            if (isinf_f(bv) && signbit_f(bv)) { " << comp("see" + std::to_string(j), MR, i) << " = false; } else { "
                                 << comp("sc" + std::to_string(j), MR, i) << " += bv; }\n        }\n"; });
                    s << "        seen = seen | see" << j << ";\n";
                }
                s << "        mx = select(mx, max(mx, sc" << j << "), see" << j << ");\n";
            }
            s << "        Ps[tx * 16u + ty] = mx;\n";
            if (has_bias)
                each_row([&](int64_t i)
                         { s << "        if (" << comp("seen", MR, i) << ") { atomicStore(&Any[ty * " << MR << "u + " << i << "u], stamp); }\n"; });
            s << "        workgroupBarrier();\n"
                 "        mx = Ps[ty];\n"
                 "        for (var e = 1u; e < 16u; e++) { mx = max(mx, Ps[e * 16u + ty]); }\n";
            if (has_bias)
            {
                s << "        var any = " << BR << "(false);\n";
                each_row([&](int64_t i)
                         { s << "        " << comp("any", MR, i) << " = atomicLoad(&Any[ty * " << MR << "u + " << i << "u]) == stamp;\n"; });
            }
            else
                s << "        let any = q_ok & (" << BR << "(P.causal == 0u) | (" << vec_type(MR, "u32") << "(kt) <= q_idx));\n";
            s << "        let mn = select(m, select(mx, max(m, mx), started), any);\n"
              << "        let alpha = select(" << TR << "(1.0), exp(m - mn), started & any);\n"
              << "        m = mn;\n        started = started | any;\n        lsum = lsum * alpha;\n";
            each_row([&](int64_t i)
                     { s << rep(MG, "        o" + std::to_string(i) + "_$ = o" + std::to_string(i) + "_$ * " + comp("alpha", MR, i) + ";\n"); });
            s << "        workgroupBarrier();\n";
            // probabilities (each thread keeps a partial row sum)
            for (int64_t j = 0; j < MC; ++j)
                s << "        let p" << j << " = select(" << TR << "(0.0), exp(sc" << j << " - m), see" << j << ");\n"
                  << "        Ps[(tx * " << MC << "u + " << j << "u) * 16u + ty] = p" << j << ";\n"
                  << "        lsum += p" << j << ";\n";
            s << rep(NV, "        {\n            let e = lid + $u * 256u;\n            if (e < C * VQ) {\n"
                         "                let x = select(vec4<f32>(0.0), vr$, kt + e / VQ < kend);\n"
                         "                KV[e] = x;\n"
                         "                if (any_nonfinite(x)) { atomicStore(&Odd, stamp); }\n            }\n        }\n")
              << "        workgroupBarrier();\n"
                 "        let odd = atomicLoad(&Odd) == stamp;\n"
              << prefetch_v;
            // output += P V. inf / NaN values of masked keys (p == 0) don't
            // count: tiles holding any take a slower loop of their own (a
            // branch inside a common loop costs ~20%).
            for (const bool odd : {true, false})
            {
                s << (odd ? "        if (odd) {\n" : "        } else {\n")
                  << "        for (var j = 0u; j < C; j++) {\n"
                     "            let pv = Ps[j * 16u + ty];\n";
                if (MV < 4)
                    s << "            let vv0 = " << quad_part("KV", "j * VQ", "tx", MV) << ";\n"; // (robust: idle lanes read other keys)
                else
                {
                    const std::string quad = "tx * " + std::to_string(MG) + "u + $u";
                    s << rep(MG, "            let vv$ = KV[j * VQ + " + (VQ == 16 * MG ? quad : "min(" + quad + ", VQ - 1u)") + "];\n");
                }
                each_row([&](int64_t i)
                         { s << (odd ? "            if (" + comp("pv", MR, i) + " != 0.0) { " : "            ")
                             << rep(MG, "o" + std::to_string(i) + "_$ += " + comp("pv", MR, i) + " * vv$; ") << (odd ? "}\n" : "\n"); });
                s << "        }\n";
            }
            s << "        }\n"
                 "    }\n"
                 "    workgroupBarrier();\n"
                 "    Ps[tx * 16u + ty] = lsum;\n"
                 "    workgroupBarrier();\n"
                 "    lsum = Ps[ty];\n"
                 "    for (var e = 1u; e < 16u; e++) { lsum += Ps[e * 16u + ty]; }\n"
                 "    let obase = P.offs[3] + b * P.so[0] + h * P.so[1];\n";
            each_row([&](int64_t i)
                     {
                         s << "    if (row + " << i << "u < P.Lq) {\n"
                           << "        let ob = obase + (row + " << i << "u) * P.so[2];\n"
                           << "        let ok = " << comp("started", MR, i) << ";\n";
                         for (int64_t g = 0; g < MG; ++g)
                             for (int64_t c = 0; c < MV; ++c)
                                 s << "        {\n            let d = tx * " << MG * MV << "u + " << g * MV + c << "u;\n"
                                   << "            let y = select(0.0, " << comp("o" + std::to_string(i) + "_" + std::to_string(g), MV, c) << " / "
                                   << comp("lsum", MR, i) << ", ok);\n"
                                   << "            if (d < " << Dv << "u) { raw_sto(ob + d * P.so[3], "
                                   << wgsl::convert("y", CT::F32, wgsl::compute_type(out.scalar_type())) << "); }\n        }\n";
                         s << "        if (tx == 0u) {\n"
                              "            var lv = bitcast<f32>(INF_BITS | 0x80000000u);\n"
                           << "            if (ok) { lv = " << comp("m", MR, i) << " + log(" << comp("lsum", MR, i) << "); }\n"
                           << "            raw_stl(P.offs2[1] + (b * P.Hq + h) * P.Lq + row + " << i << "u, lv);\n"
                              "        }\n    }\n"; });
            s << "}\n"
                 "fn any_nonfinite(x: vec4<f32>) -> bool { return any((bitcast<vec4<u32>>(x) & vec4<u32>(INF_BITS)) == vec4<u32>(INF_BITS)); }\n";
            return s.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make, "attention");

        auto u = [](int64_t x) { return checked_u32(x, "attention size"); };
        core::Params p;
        p.u32(u(B)).u32(u(Hq)).u32(u(Hk)).u32(u(Lq)).u32(u(Lk)).u32(causal ? 1u : 0u).u32(0).u32(0);
        for (const at::Tensor *t : {&q, &k, &v, &out})
            for (int d = 0; d < 4; ++d)
                p.u32(u(t->stride(d)));
        for (int d = 0; d < 4; ++d)
            p.u32(has_bias ? u(bias.stride(d)) : 0u);
        p.u32(bs.offset(q_r)).u32(bs.offset(k_r)).u32(bs.offset(v_r)).u32(bs.offset(out_r));
        p.u32(has_bias ? bs.offset(b_r) : 0u).u32(bs.offset(lse_r)).u32(0).u32(0);
        p.f32(static_cast<float>(scale)).u32(0).u32(0).u32(0);
        const uint32_t maxd = core::Context::get().limits().maxComputeWorkgroupsPerDimension;
        core::Grid g;
        g.x = static_cast<uint32_t>((Lq + R - 1) / R);
        g.y = static_cast<uint32_t>(Hq);
        g.z = static_cast<uint32_t>(B);
        TORCH_CHECK(g.x <= maxd && g.y <= maxd && g.z <= maxd, "torch_webgpu: attention too large for one dispatch");
        core::launch(pipeline, bs.buffers(), p.data(), p.size(), g);
    }

    }

    namespace
    {
        int64_t forward_bytes(const FlashTile &t, int64_t d, int64_t dv)
        {
            return 4 * (t.rows * d + t.keys * std::max(d, (dv + 3) / 4 * 4) + t.rows * t.keys + t.rows + 1);
        }

        // Tile for `blocks` blocks of 16 query rows: more rows per workgroup
        // reuse each loaded key more, as long as enough workgroups remain to
        // keep the GPU busy. {0, 0} if nothing fits the device.
        FlashTile pick_tile(int64_t blocks, int64_t d, int64_t dv)
        {
            const int64_t avail = core::Context::get().limits().maxComputeWorkgroupStorageSize;
            constexpr int64_t kBusy = 96; // workgroups
            // (64 rows leave no room for 64 keys at the common d = 64)
            const bool wide = d <= 48 || d > 64;
            for (const FlashTile t : {FlashTile{64, 32}, {64, 16}, {32, 64}, {32, 32}, {32, 16}, {16, 64}, {16, 32}, {16, 16}})
                if (forward_bytes(t, d, dv) <= avail && (t.rows == 16 || blocks * 16 / t.rows >= kBusy) && (t.rows < 64 || wide))
                    return t;
            return forward_bytes({16, 16}, d, dv) <= avail ? FlashTile{16, 16} : FlashTile{0, 0};
        }
    }

    bool attention_fits(int64_t d, int64_t dv)
    {
        return d >= 1 && dv >= 1 && d <= kAttentionMaxHeadDim && dv <= kAttentionMaxHeadDim && pick_tile(1, d, dv).rows > 0;
    }

    void run_attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &bias,
                       bool causal, double scale, const at::Tensor &out, const at::Tensor &lse)
    {
        if (out.numel() == 0)
            return;
        TORCH_INTERNAL_ASSERT(q.size(1) % k.size(1) == 0 && attention_fits(q.size(3), v.size(3)));
        const FlashTile tile = pick_tile(q.size(0) * q.size(1) * ((q.size(2) + 15) / 16), q.size(3), v.size(3));
        run_attention_tiled(q, k, v, bias, causal, scale, out, lse, tile);
    }

    void run_attention_score_grads(const at::Tensor &s, const at::Tensor &gv, const at::Tensor &bias,
                                   const at::Tensor &stats, bool causal, int64_t q0, double scale, double grad_scale)
    {
        TORCH_INTERNAL_ASSERT(s.dim() == 4 && s.is_contiguous() && gv.is_contiguous() && stats.is_contiguous());
        TORCH_INTERNAL_ASSERT(s.scalar_type() == at::kFloat && gv.scalar_type() == at::kFloat);
        const int64_t B = s.size(0), H = s.size(1), Lq = s.size(2), Lk = s.size(3);
        if (s.numel() == 0)
            return;
        const bool has_bias = bias.defined();
        core::BindingSet bs;
        const int s_r = bs.add(s, true), g_r = bs.add(gv, true), t_r = bs.add(stats);
        const int b_r = has_bias ? bs.add(bias) : -1;
        bs.finalize();
        auto bind = [&](int r) { return "buf" + std::to_string(bs.binding(r)); };
        std::ostringstream key;
        key << "attn_score_grads|" << (has_bias ? int(bias.scalar_type()) : -1) << '|' << bs.binding(s_r) << bs.binding(g_r)
            << bs.binding(t_r) << (has_bias ? bs.binding(b_r) : -1);
        auto make = [&]()
        {
            std::ostringstream w;
            w << wgsl::prelude() << math_wgsl()
              << "struct Params { n: u32, stride: u32, Lq: u32, Lk: u32, H: u32, B: u32, causal: u32, scale: f32,\n"
                 "  sb: vec4<u32>, offs: vec4<u32>, q0: u32, grad_scale: f32, _p1: u32, _p2: u32, };\n";
            const auto &bb = bs.bindings();
            for (size_t i = 0; i < bb.size(); ++i)
                w << "@group(0) @binding(" << i << ") var<storage, " << (bb[i].written ? "read_write" : "read") << "> buf" << i
                  << ": array<u32>;\n";
            w << "@group(0) @binding(" << bb.size() << ") var<uniform> P: Params;\n";
            if (has_bias)
                emit_loader(w, "ldb", bind(b_r), bias.scalar_type());
            w << "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                 "    let i = gid.x + gid.y * P.stride;\n    if (i >= P.n) { return; }\n"
                 "    let row = i / P.Lk;\n    let kj = i % P.Lk;\n    let qi = row % P.Lq;\n"
                 "    var see = P.causal == 0u || kj <= P.q0 + qi;\n"
              << "    var x = bitcast<f32>(" << bind(s_r) << "[P.offs[0] + i]) * P.scale;\n"
              << "    let g = bitcast<f32>(" << bind(g_r) << "[P.offs[1] + i]);\n"
                 "    let rows = P.B * P.H * P.Lq;\n";
            for (const char *n : {"m", "l", "go"})
                w << "    let " << n << " = bitcast<f32>(" << bind(t_r) << "[P.offs[2] + row"
                  << (n[0] == 'm' ? "" : n[0] == 'l' ? " + rows" : " + 2u * rows") << "]);\n";
            if (has_bias)
                w << "    let hr = row / P.Lq;\n"
                     "    let bv = ldb(P.offs[3] + (hr / P.H) * P.sb[0] + (hr % P.H) * P.sb[1] + qi * P.sb[2] + kj * P.sb[3]);\n"
                     "    if (isinf_f(bv) && signbit_f(bv)) { see = false; } else { x += bv; }\n";
            w << "    var p = 0.0;\n    var ds = 0.0;\n"
                 "    if (see) { p = exp(x - m) / l; ds = p * (g - go) * P.grad_scale; }\n"
              << "    " << bind(s_r) << "[P.offs[0] + i] = bitcast<u32>(p);\n"
              << "    " << bind(g_r) << "[P.offs[1] + i] = bitcast<u32>(ds);\n}\n";
            return w.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make, "attention_score_grads");
        auto u = [](int64_t x) { return checked_u32(x, "attention size"); };
        const auto grid = core::grid_1d(static_cast<uint64_t>(s.numel()), 256);
        core::Params p;
        p.u32(u(s.numel())).u32(grid.row_stride).u32(u(Lq)).u32(u(Lk)).u32(u(H)).u32(u(B)).u32(causal ? 1u : 0u).f32(static_cast<float>(scale));
        for (int d = 0; d < 4; ++d)
            p.u32(has_bias ? u(bias.stride(d)) : 0u);
        p.u32(bs.offset(s_r)).u32(bs.offset(g_r)).u32(bs.offset(t_r)).u32(has_bias ? bs.offset(b_r) : 0u);
        p.u32(u(q0)).f32(static_cast<float>(grad_scale)).u32(0).u32(0);
        core::launch(pipeline, bs.buffers(), p.data(), p.size(), grid);
    }

    namespace
    {
        // Key capacity of the decode kernel's shared score buffer: a power of
        // two >= lk (at least 256), within the device's workgroup storage.
        int64_t decode_capacity(int64_t lk, int64_t d)
        {
            const int64_t avail = core::Context::get().limits().maxComputeWorkgroupStorageSize;
            int64_t cap = 256;
            while (cap < lk)
                cap *= 2;
            const int64_t bytes = 4 * (cap + d + 2 * 256);
            return bytes <= avail ? cap : 0;
        }
    }

    bool attention_decode_fits(int64_t lk, int64_t d, int64_t dv)
    {
        return d >= 1 && dv >= 1 && d <= 256 && dv <= 256 && lk >= 1 && decode_capacity(256, d) > 0;
    }

    void run_attention_decode(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &bias,
                              bool causal, double scale, const at::Tensor &out, const at::Tensor &lse)
    {
        const int64_t B = q.size(0), Hq = q.size(1), Lq = q.size(2), D = q.size(3);
        const int64_t Hk = k.size(1), Lk = k.size(2), Dv = v.size(3);
        if (out.numel() == 0)
            return;
        TORCH_INTERNAL_ASSERT(Hq % Hk == 0 && attention_decode_fits(Lk, D, Dv));
        // Long contexts: keys split into chunks of 128 across workgroups
        // (flash decoding); partial results are merged by a second kernel.
        // At most 64 splits (the merge reads every split's partials); chunks
        // grow in powers of two for very long contexts.
        int64_t chunk = 128;
        while ((Lk + chunk - 1) / chunk > 64)
            chunk *= 2;
        const int64_t NS = Lk > 128 ? (Lk + chunk - 1) / chunk : 1;
        const int64_t CAP = NS > 1 ? chunk : decode_capacity(Lk, D);
        TORCH_CHECK(CAP > 0 && 4 * (CAP + D + 2 * 256) <=
                                   int64_t(core::Context::get().limits().maxComputeWorkgroupStorageSize),
                    "torch_webgpu: attention key chunk exceeds the device's workgroup storage");
        int64_t DVP = 1;
        while (DVP < Dv)
            DVP *= 2;
        const int64_t G = 256 / DVP; // key groups in the PV product
        const bool has_bias = bias.defined();
        // TPK lanes share a key's dot product (each a slice of D, its loads
        // independent), so a workgroup scores 256 / TPK keys per pass: short
        // contexts take one pass instead of a long serial loop per thread.
        const int64_t keys = std::min(Lk, NS > 1 ? chunk : Lk);
        int64_t TPK = 1;
        while (TPK < 8 && 256 / (TPK * 2) >= keys && D % (TPK * 2) == 0)
            TPK *= 2;
        const int64_t KPP = 256 / TPK;

        const bool split = NS > 1;
        // Partials per (b, h, query, split): [m, l, o_0 .. o_{Dv-1}].
        at::Tensor part = split ? at::empty({B, Hq, Lq, NS, Dv + 2}, q.options().dtype(at::kFloat)) : at::Tensor();

        core::BindingSet bs;
        const int out_r = split ? bs.add(part, true) : bs.add(out, true, wgsl::is_subword(out.scalar_type()));
        const int lse_r = split ? -1 : bs.add(lse, true);
        const int q_r = bs.add(q), k_r = bs.add(k), v_r = bs.add(v);
        const int b_r = has_bias ? bs.add(bias) : -1;
        bs.finalize();
        auto bind = [&](int r) { return "buf" + std::to_string(bs.binding(r)); };

        std::ostringstream key;
        key << "attn_decode|" << D << ',' << Dv << ',' << CAP << ',' << split << ',' << TPK << '|' << int(q.scalar_type()) << int(k.scalar_type())
            << int(v.scalar_type()) << int(out.scalar_type()) << (has_bias ? int(bias.scalar_type()) : -1) << '|'
            << bs.binding(out_r) << (split ? -1 : bs.binding(lse_r)) << bs.binding(q_r) << bs.binding(k_r)
            << bs.binding(v_r) << (has_bias ? bs.binding(b_r) : -1) << bs.bindings().size();
        auto make = [&]()
        {
            std::ostringstream s;
            s << wgsl::prelude() << math_wgsl();
            s << "struct Params {\n"
                 "  B: u32, Hq: u32, Hk: u32, Lq: u32,\n"
                 "  Lk: u32, causal: u32, NS: u32, _p1: u32,\n"
                 "  sq: vec4<u32>, sk: vec4<u32>, sv: vec4<u32>, so: vec4<u32>, sb: vec4<u32>,\n"
                 "  offs: vec4<u32>, offs2: vec4<u32>,\n"
                 "  scale: f32, _f0: u32, _f1: u32, _f2: u32,\n"
                 "};\n";
            const auto &bb = bs.bindings();
            for (size_t i = 0; i < bb.size(); ++i)
                s << "@group(0) @binding(" << i << ") var<storage, " << (bb[i].written ? "read_write" : "read") << "> buf" << i
                  << ": array<" << (bb[i].atomic ? "atomic<u32>" : "u32") << ">;\n";
            s << "@group(0) @binding(" << bb.size() << ") var<uniform> P: Params;\n";
            auto ld = [&](const char *name, int r, const at::Tensor &t)
            {
                s << wgsl::load_fn(std::string("raw_") + name, bind(r), t.scalar_type(), false);
                s << "fn " << name << "(i: u32) -> f32 { return "
                  << wgsl::convert(std::string("raw_") + name + "(i)", wgsl::compute_type(t.scalar_type()), CT::F32) << "; }\n";
            };
            ld("ldq", q_r, q);
            ld("ldk", k_r, k);
            ld("ldv", v_r, v);
            if (has_bias)
                ld("ldb", b_r, bias);
            if (split)
                s << "fn st_part(i: u32, v: f32) { " << bind(out_r) << "[i] = bitcast<u32>(v); }\n";
            else
            {
                s << wgsl::store_fn("raw_sto", bind(out_r), out.scalar_type());
                s << wgsl::store_fn("raw_stl", bind(lse_r), at::kFloat);
            }
            s << "const CHUNK: u32 = " << CAP << "u;\n";
            // S holds score bits; MASKED (the -inf pattern) marks invisible
            // keys and is only ever compared as an integer (fast-math safe).
            s << "const MASKED: u32 = 0xff800000u;\n"
              << "var<workgroup> Qs: array<f32, " << D << ">;\n"
              << "var<workgroup> S: array<u32, " << CAP << ">;\n"
              << "var<workgroup> R: array<f32, 256>;\n"
              << "var<workgroup> RC: array<u32, 256>;\n";
            s << "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) l3: vec3<u32>) {\n"
                 "    let lid = l3.x;\n"
                 "    let qi = wid.x / P.NS;\n    let sid = wid.x % P.NS;\n    let h = wid.y;\n    let b = wid.z;\n"
                 "    let k0 = sid * CHUNK;\n    let k1 = min(P.Lk, k0 + CHUNK);\n"
                 "    let hk = h / (P.Hq / P.Hk);\n"
                 "    let qbase = P.offs[0] + b * P.sq[0] + h * P.sq[1] + qi * P.sq[2];\n"
                 "    let kbase = P.offs[1] + b * P.sk[0] + hk * P.sk[1];\n"
                 "    let vbase = P.offs[2] + b * P.sv[0] + hk * P.sv[1];\n"
              << "    for (var d = lid; d < " << D << "u; d += 256u) { Qs[d] = ldq(qbase + d * P.sq[3]); }\n"
                 "    workgroupBarrier();\n"
                 // scores and the running max of visible keys: lane `part` of key
                 // slot `ks` sums dims [part * DT, (part + 1) * DT)
                 "    var mx = 0.0;\n    var cnt = 0u;\n"
              << "    let ks = lid / " << TPK << "u;\n    let part = lid % " << TPK << "u;\n"
              << "    for (var j0 = k0; j0 < k1; j0 += " << KPP << "u) {\n"
                 "        let j = j0 + ks;\n"
                 "        var visible = j < k1 && (P.causal == 0u || j <= qi);\n"
                 "        var sc = 0.0;\n"
                 "        if (visible) {\n"
              << "            let kr = kbase + j * P.sk[2];\n"
              << "            let d0 = part * " << D / TPK << "u;\n";
            const int64_t DT = D / TPK;
            if (DT % 4 == 0)
                // Four independent partial sums: the loads overlap instead of
                // forming one dependent chain.
                s << "            var s4 = vec4<f32>(0.0);\n"
                  << "            for (var d = d0; d < d0 + " << DT << "u; d += 4u) {\n"
                     "                s4 += vec4<f32>(Qs[d], Qs[d + 1u], Qs[d + 2u], Qs[d + 3u]) * vec4<f32>(ldk(kr + d * P.sk[3]), "
                     "ldk(kr + (d + 1u) * P.sk[3]), ldk(kr + (d + 2u) * P.sk[3]), ldk(kr + (d + 3u) * P.sk[3]));\n"
                     "            }\n"
                     "            sc = (s4.x + s4.y) + (s4.z + s4.w);\n";
            else
                s << "            for (var d = d0; d < d0 + " << DT << "u; d++) { sc += Qs[d] * ldk(kr + d * P.sk[3]); }\n";
            if (TPK > 1)
                s << "        }\n"
                     "        R[lid] = sc;\n"
                     "        workgroupBarrier();\n"
                     "        if (part == 0u && visible) {\n"
                     "            sc = R[lid];\n"
                  << "            for (var e = 1u; e < " << TPK << "u; e++) { sc += R[lid + e]; }\n";
            s << "            sc = sc * P.scale;\n";
            if (has_bias)
                s << "            let bv = ldb(P.offs2[0] + b * P.sb[0] + h * P.sb[1] + qi * P.sb[2] + j * P.sb[3]);\n"
                     "            if (isinf_f(bv) && signbit_f(bv)) { visible = false; } else { sc += bv; }\n";
            s << "        }\n"
                 "        if (part == 0u && j < k1) {\n"
                 "            if (visible) {\n"
                 "                if (cnt == 0u || sc > mx) { mx = sc; }\n"
                 "                cnt += 1u;\n"
                 "                S[j - k0] = bitcast<u32>(sc);\n"
                 "            } else {\n"
                 "                S[j - k0] = MASKED;\n"
                 "            }\n"
                 "        }\n";
            if (TPK > 1)
                s << "        workgroupBarrier();\n";
            s << "    }\n"
                 "    R[lid] = mx;\n    RC[lid] = cnt;\n"
                 "    workgroupBarrier();\n"
                 "    for (var st = 128u; st > 0u; st >>= 1u) {\n"
                 "        if (lid < st) {\n"
                 "            let c2 = RC[lid + st];\n"
                 "            if (c2 > 0u && (RC[lid] == 0u || R[lid + st] > R[lid])) { R[lid] = R[lid + st]; }\n"
                 "            RC[lid] += c2;\n"
                 "        }\n"
                 "        workgroupBarrier();\n"
                 "    }\n"
                 "    let m = R[0];\n    let any = RC[0] > 0u;\n"
                 "    workgroupBarrier();\n"
                 // probabilities (unnormalized) and their sum
                 "    var ls = 0.0;\n"
                 "    for (var j = k0 + lid; j < k1; j += 256u) {\n"
                 "        var p = 0.0;\n"
                 "        if (S[j - k0] != MASKED) { p = exp(bitcast<f32>(S[j - k0]) - m); }\n"
                 "        S[j - k0] = bitcast<u32>(p);\n"
                 "        ls += p;\n"
                 "    }\n"
                 "    R[lid] = ls;\n"
                 "    workgroupBarrier();\n"
                 "    for (var st = 128u; st > 0u; st >>= 1u) {\n"
                 "        if (lid < st) { R[lid] += R[lid + st]; }\n"
                 "        workgroupBarrier();\n"
                 "    }\n"
                 "    let lsum = R[0];\n"
                 "    workgroupBarrier();\n"
                 // PV: thread (g, d) sums keys j = g (mod G) for output dim d
              << "    let g = lid / " << DVP << "u;\n    let d = lid % " << DVP << "u;\n"
                 "    var acc = 0.0;\n"
              << "    if (d < " << Dv << "u) {\n"
              << "        var j = k0 + g;\n"
              << "        for (; j + " << 3 * G << "u < k1; j += " << 4 * G << "u) {\n"
                 "            let v0 = ldv(vbase + j * P.sv[2] + d * P.sv[3]);\n"
              << "            let v1 = ldv(vbase + (j + " << G << "u) * P.sv[2] + d * P.sv[3]);\n"
              << "            let v2 = ldv(vbase + (j + " << 2 * G << "u) * P.sv[2] + d * P.sv[3]);\n"
              << "            let v3 = ldv(vbase + (j + " << 3 * G << "u) * P.sv[2] + d * P.sv[3]);\n"
                 // (masked keys have p == 0: skip their values, which may be inf / NaN)
                 "            let p0 = bitcast<f32>(S[j - k0]);\n"
              << "            let p1 = bitcast<f32>(S[j + " << G << "u - k0]);\n"
              << "            let p2 = bitcast<f32>(S[j + " << 2 * G << "u - k0]);\n"
              << "            let p3 = bitcast<f32>(S[j + " << 3 * G << "u - k0]);\n"
                 "            acc += select(0.0, p0 * v0, p0 != 0.0) + select(0.0, p1 * v1, p1 != 0.0) + "
                 "select(0.0, p2 * v2, p2 != 0.0) + select(0.0, p3 * v3, p3 != 0.0);\n"
                 "        }\n"
              << "        for (; j < k1; j += " << G << "u) {\n"
                 "            let p = bitcast<f32>(S[j - k0]);\n"
                 "            if (p != 0.0) { acc += p * ldv(vbase + j * P.sv[2] + d * P.sv[3]); }\n"
                 "        }\n"
                 "    }\n"
                 "    R[lid] = acc;\n"
                 "    workgroupBarrier();\n"
              << "    if (lid < " << DVP << "u && d < " << Dv << "u) {\n"
                 "        var y = 0.0;\n"
              << "        for (var gg = 0u; gg < " << G << "u; gg++) { y += R[gg * " << DVP << "u + d]; }\n";
            if (split)
                s << "        let pb = P.offs[3] + (((b * P.Hq + h) * P.Lq + qi) * P.NS + sid) * " << Dv + 2 << "u;\n"
                     "        st_part(pb + 2u + d, select(0.0, y, any));\n"
                     "        if (lid == 0u) { st_part(pb, select(0.0, m, any)); st_part(pb + 1u, select(0.0, lsum, any)); }\n"
                     "    }\n"
                     "}\n";
            else
                s << "        if (any) { y = y / lsum; } else { y = 0.0; }\n"
                     "        let obase = P.offs[3] + b * P.so[0] + h * P.so[1] + qi * P.so[2];\n"
                  << "        raw_sto(obase + d * P.so[3], " << wgsl::convert("y", CT::F32, wgsl::compute_type(out.scalar_type())) << ");\n"
                     "    }\n"
                     "    if (lid == 0u) {\n"
                     "        var lv = bitcast<f32>(INF_BITS | 0x80000000u);\n"
                     "        if (any) { lv = m + log(lsum); }\n"
                     "        raw_stl(P.offs2[1] + (b * P.Hq + h) * P.Lq + qi, lv);\n"
                     "    }\n"
                     "}\n";
            return s.str();
        };
        const auto &pipeline = core::get_pipeline(key.str(), make, "attention_decode");

        auto u = [](int64_t x) { return checked_u32(x, "attention size"); };
        core::Params p;
        p.u32(u(B)).u32(u(Hq)).u32(u(Hk)).u32(u(Lq)).u32(u(Lk)).u32(causal ? 1u : 0u).u32(u(NS)).u32(0);
        for (const at::Tensor *t : {&q, &k, &v, &out})
            for (int d = 0; d < 4; ++d)
                p.u32(u(t->stride(d)));
        for (int d = 0; d < 4; ++d)
            p.u32(has_bias ? u(bias.stride(d)) : 0u);
        p.u32(bs.offset(q_r)).u32(bs.offset(k_r)).u32(bs.offset(v_r)).u32(bs.offset(out_r));
        p.u32(has_bias ? bs.offset(b_r) : 0u).u32(split ? 0u : bs.offset(lse_r)).u32(0).u32(0);
        const float sc = static_cast<float>(scale);
        uint32_t scw;
        std::memcpy(&scw, &sc, 4);
        p.u32(scw).u32(0).u32(0).u32(0);
        const uint32_t maxd = core::Context::get().limits().maxComputeWorkgroupsPerDimension;
        core::Grid g;
        g.x = static_cast<uint32_t>(Lq * NS);
        g.y = static_cast<uint32_t>(Hq);
        g.z = static_cast<uint32_t>(B);
        TORCH_CHECK(g.x <= maxd && g.y <= maxd && g.z <= maxd, "torch_webgpu: attention too large for one dispatch");
        core::launch(pipeline, bs.buffers(), p.data(), p.size(), g);
        if (!split)
            return;

        // Merge the splits: m = max m_s, L = sum l_s e^(m_s - m),
        // out = sum o_s e^(m_s - m) / L (splits without visible keys have l = 0).
        core::BindingSet cbs;
        const int c_part = cbs.add(part);
        const int c_out = cbs.add(out, true, wgsl::is_subword(out.scalar_type()));
        const int c_lse = cbs.add(lse, true);
        cbs.finalize();
        auto cbind = [&](int r) { return "buf" + std::to_string(cbs.binding(r)); };
        std::ostringstream ckey;
        ckey << "attn_decode_combine|" << Dv << '|' << int(out.scalar_type()) << '|' << cbs.binding(c_part)
             << cbs.binding(c_out) << cbs.binding(c_lse) << cbs.bindings().size();
        auto cmake = [&]()
        {
            std::ostringstream s;
            s << wgsl::prelude() << math_wgsl();
            s << "struct Params {\n"
                 "  B: u32, Hq: u32, Lq: u32, NS: u32,\n"
                 "  so: vec4<u32>,\n"
                 "  offs: vec4<u32>,\n"
                 "};\n";
            const auto &bb = cbs.bindings();
            for (size_t i = 0; i < bb.size(); ++i)
                s << "@group(0) @binding(" << i << ") var<storage, " << (bb[i].written ? "read_write" : "read") << "> buf" << i
                  << ": array<" << (bb[i].atomic ? "atomic<u32>" : "u32") << ">;\n";
            s << "@group(0) @binding(" << bb.size() << ") var<uniform> P: Params;\n";
            s << "fn ldp(i: u32) -> f32 { return bitcast<f32>(" << cbind(c_part) << "[P.offs[0] + i]); }\n";
            s << wgsl::store_fn("raw_sto", cbind(c_out), out.scalar_type());
            s << wgsl::store_fn("raw_stl", cbind(c_lse), at::kFloat);
            s << "const W: u32 = " << Dv + 2 << "u;\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) l3: vec3<u32>) {\n"
                 "    let lid = l3.x;\n    let qi = wid.x;\n    let h = wid.y;\n    let b = wid.z;\n"
                 "    let base = ((b * P.Hq + h) * P.Lq + qi) * P.NS * W;\n"
                 "    var m = 0.0;\n    var any = false;\n"
                 "    for (var s = 0u; s < P.NS; s++) {\n"
                 "        if (ldp(base + s * W + 1u) > 0.0) {\n"
                 "            let ms = ldp(base + s * W);\n"
                 "            if (!any || ms > m) { m = ms; }\n"
                 "            any = true;\n"
                 "        }\n"
                 "    }\n"
                 "    var L = 0.0;\n"
                 "    for (var s = 0u; s < P.NS; s++) {\n"
                 "        let ls = ldp(base + s * W + 1u);\n"
                 "        if (ls > 0.0) { L += ls * exp(ldp(base + s * W) - m); }\n"
                 "    }\n"
              << "    for (var d = lid; d < " << Dv << "u; d += 256u) {\n"
                 "        var y = 0.0;\n"
                 "        for (var s = 0u; s < P.NS; s++) {\n"
                 "            let ls = ldp(base + s * W + 1u);\n"
                 "            if (ls > 0.0) { y += ldp(base + s * W + 2u + d) * exp(ldp(base + s * W) - m); }\n"
                 "        }\n"
                 "        if (any) { y = y / L; } else { y = 0.0; }\n"
                 "        let obase = P.offs[1] + b * P.so[0] + h * P.so[1] + qi * P.so[2];\n"
              << "        raw_sto(obase + d * P.so[3], " << wgsl::convert("y", CT::F32, wgsl::compute_type(out.scalar_type())) << ");\n"
                 "    }\n"
                 "    if (lid == 0u) {\n"
                 "        var lv = bitcast<f32>(INF_BITS | 0x80000000u);\n"
                 "        if (any) { lv = m + log(L); }\n"
                 "        raw_stl(P.offs[2] + (b * P.Hq + h) * P.Lq + qi, lv);\n"
                 "    }\n"
                 "}\n";
            return s.str();
        };
        const auto &cpipe = core::get_pipeline(ckey.str(), cmake, "attention_decode_combine");
        core::Params cp;
        cp.u32(u(B)).u32(u(Hq)).u32(u(Lq)).u32(u(NS));
        for (int d = 0; d < 4; ++d)
            cp.u32(u(out.stride(d)));
        cp.u32(cbs.offset(c_part)).u32(cbs.offset(c_out)).u32(cbs.offset(c_lse)).u32(0);
        core::Grid cg;
        cg.x = static_cast<uint32_t>(Lq);
        cg.y = static_cast<uint32_t>(Hq);
        cg.z = static_cast<uint32_t>(B);
        core::launch(cpipe, cbs.buffers(), cp.data(), cp.size(), cg);
    }
}
