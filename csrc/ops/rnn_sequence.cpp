// Whole-sequence nn.LSTM / nn.GRU / nn.RNN layers.
//
// PyTorch's composite implementation runs every time step as separate ops.
// Here one layer and direction is one op (webgpu::_rnn_layer):
//   - the input products of all steps are one GEMM;
//   - the recurrence is one shader, which folds the hidden-to-hidden product
//     and the gates together. It has two forms: "steps" (one dispatch per
//     time step, split over many workgroups) and "sequence" (one workgroup
//     per batch element walks through all steps, keeping the hidden state in
//     workgroup memory: no dispatch per step, but only one GPU core per
//     sequence, so for small hidden sizes). Very large steps take the
//     product out again, into the general GEMM;
//   - backward runs the recurrence for the gradients of the gates' inputs;
//     every weight gradient is then one matrix product over the sequence.
// Dropout and the stacking of layers are ordinary differentiable ops around
// it. What isn't covered (projections, torch.func transforms, forward-mode
// AD, dynamic shapes) uses the composite implementation.
//
// Sequences are stored as rows: [T, B, *] is N = T * B rows, and a packed
// sequence has its N = sum(batch_sizes) rows already.

#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <ATen/FuncTorchTLS.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/gru_native.h>
#include <ATen/ops/lstm_native.h>
#include <ATen/ops/rnn_relu_native.h>
#include <ATen/ops/rnn_tanh_native.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "core/binding_set.h"
#include "kernels/math.h"
#include "kernels/shader_kit.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::IntArrayRef;
    using at::Tensor;
    using at::TensorList;
    using OptTensor = std::optional<Tensor>;

    namespace
    {
        enum Mode : int64_t
        {
            kLSTM = 0,
            kGRU = 1,
            kTanh = 2,
            kRelu = 3
        };
        int64_t gates_of(int64_t mode) { return mode == kLSTM ? 4 : mode == kGRU ? 3 : 1; }
        Tensor value(const OptTensor &t) { return t.has_value() ? *t : Tensor(); }
        // The kernels compute in float32, also when backward runs under autocast.
        using NoAutocast = c10::impl::ExcludeDispatchKeyGuard;
        constexpr auto kAutocast = c10::DispatchKey::AutocastPrivateUse1;
        std::string str(int64_t v) { return std::to_string(v); }

        // TORCH_WEBGPU_RNN=composite|steps|matmul overrides the choice (tests, benchmarks).
        enum class Path
        {
            Auto,
            Composite,
            Steps,
            Matmul
        };
        Path forced_path()
        {
            const char *e = std::getenv("TORCH_WEBGPU_RNN");
            if (!e)
                return Path::Auto;
            return !std::strcmp(e, "composite") ? Path::Composite : !std::strcmp(e, "steps") ? Path::Steps : !std::strcmp(e, "matmul") ? Path::Matmul : Path::Auto;
        }
        // Up to here one 256-wide workgroup has two lanes per unit and walks
        // the sequence 2-5x faster than one dispatch per step; beyond, it is
        // ~10x slower (RTX 5090, batches of 1 to 512).
        constexpr int64_t kMaxSequenceHidden = 128;
        bool use_sequence(int64_t H)
        {
            return H <= kMaxSequenceHidden && forced_path() == Path::Auto;
        }
        // Large steps: the general GEMM's tiling beats folding the product
        // into the gates' shader.
        bool use_matmul(int64_t H, int64_t B)
        {
            const Path p = forced_path();
            return p == Path::Matmul || (p == Path::Auto && H * H * B >= (int64_t(1) << 27));
        }

        // Where the rows of each time step are.
        struct Steps
        {
            int64_t T = 0, B = 0, N = 0;
            bool packed = false;
            std::vector<int64_t> off, bs;
            Tensor table; // [T, 2] int32 (offset, batch size), packed only

            Steps(const Tensor &x, IntArrayRef batch_sizes)
            {
                packed = !batch_sizes.empty();
                T = packed ? batch_sizes.size() : x.size(0);
                B = packed ? batch_sizes[0] : x.size(1);
                for (int64_t t = 0; t < T; ++t)
                {
                    off.push_back(N);
                    bs.push_back(packed ? batch_sizes[t] : B);
                    N += bs.back();
                }
            }
            void upload(at::Device dev)
            {
                std::vector<int32_t> v;
                for (int64_t t = 0; t < T; ++t)
                {
                    v.push_back(static_cast<int32_t>(off[t]));
                    v.push_back(static_cast<int32_t>(bs[t]));
                }
                table = at::tensor(v, at::kInt).view({T, 2}).to(dev);
            }
            // The rows of t holding each sequence's first / last time step.
            Tensor first(const Tensor &t) const { return t.narrow(0, 0, B); }
            Tensor last(const Tensor &t) const
            {
                if (!packed)
                    return t.narrow(0, N - B, B);
                std::vector<int64_t> rows(B);
                for (int64_t k = 0; k < T; ++k)
                    for (int64_t b = 0; b < bs[k]; ++b)
                        rows[b] = off[k] + b;
                return t.index_select(0, at::tensor(rows, at::kLong).to(t.device()));
            }
        };

        // ------------------------------------------------------- shaders
        // Gate vectors are vec4 (LSTM: i, f, g, o; GRU: r, u, n, unused) or
        // f32 (RNN). The recurrent weight is repacked so that a unit's row
        // holds all gates of one k together.
        struct Cell
        {
            int64_t mode, H, G;
            Cell(int64_t mode, int64_t H) : mode(mode), H(H), G(gates_of(mode)) {}
            const char *type() const { return G == 1 ? "f32" : "vec4<f32>"; }
            std::string head() const
            {
                return kernels::math_wgsl() + "const H = " + str(H) + "u;\nalias V = " + type() + ";\n";
            }
            std::string gates(const char *name, const char *row) const
            {
                std::string s = std::string(name) + "_ld(" + row + ", j, 0u)";
                if (G == 1)
                    return s;
                std::string v = "V(" + s;
                for (int64_t g = 1; g < 4; ++g)
                    v += g < G ? std::string(", ") + name + "_ld(" + row + ", j + " + str(g) + "u * H, 0u)" : ", 0.0";
                return v + ")";
            }
            std::string store_gates(const char *name, const char *v) const
            {
                std::string s;
                for (int64_t g = 0; g < G; ++g)
                    s += std::string(name) + "_st(row, j + " + str(g) + "u * H, 0u, " + v + (G == 1 ? "" : std::string(".") + "xyzw"[g]) + "); ";
                return s + "\n";
            }

            // From a (the recurrent product), hp (previous h) and c (state,
            // updated): the new h. N: rows (the second half of pv is c).
            std::string forward(bool save, bool bias) const
            {
                std::string s = "let x = " + gates("xg", "row") + ";\n";
                switch (mode)
                {
                case kLSTM:
                    s += "let s = x + a;\nlet w = V(sigmoid_f(s.x), sigmoid_f(s.y), tanh_f(s.z), sigmoid_f(s.w));\n";
                    s += save ? "pv_st(row + N, j, 0u, c);\n" : "";
                    s += "c = w.y * c + w.x * w.z;\nlet h = w.w * tanh_f(c);\n";
                    break;
                case kGRU:
                    s += std::string("let hn = a.z") + (bias ? " + bh_ld(j, 0u, 0u)" : "") + ";\n" +
                         "let gr = sigmoid_f(x.x + a.x);\nlet gu = sigmoid_f(x.y + a.y);\nlet gn = tanh_f(x.z + gr * hn);\n"
                         "let w = V(gr, gu, gn, hn);\nlet h = gn + gu * (hp - gn);\n";
                    break;
                default:
                    s += mode == kTanh ? "let h = tanh_f(x + a);\n" : "let s = x + a;\nlet h = select(0.0, s, s > 0.0);\n";
                    s += "let w = h;\n";
                }
                if (save)
                    s += "ws_st(row, j, 0u, w);\npv_st(row, j, 0u, hp);\n";
                return s + "y_st(row, j, 0u, h);\n";
            }

            // From dh (gradient of h) and c (carried state gradient, updated):
            // e, the gradient of the recurrent product, and the stored
            // gradients of the gates' inputs. (r, g, k, l, q, i, t, b, v and
            // N are taken by the surrounding shaders.)
            std::string backward() const
            {
                std::string s = "let w = ws_ld(row, j, 0u);\n";
                switch (mode)
                {
                case kLSTM:
                    s += R"(let cp = pv_ld(row + N, j, 0u);
let ct = tanh_f(w.y * cp + w.x * w.z);
let y = dh * w.w * (1.0 - ct * ct) + c;
let e = V(y * w.z * (1.0 - w.x) * w.x, y * cp * (1.0 - w.y) * w.y, y * w.x * (1.0 - w.z * w.z), dh * ct * (1.0 - w.w) * w.w);
c = y * w.y;
)";
                    return s + store_gates("d", "e");
                case kGRU:
                    s += R"(let gh = dh + c;
let gn = gh * (1.0 - w.y) * (1.0 - w.z * w.z);
let gu = gh * (pv_ld(row, j, 0u) - w.z) * (1.0 - w.y) * w.y;
let gr = gn * w.w * (1.0 - w.x) * w.x;
let e = V(gr, gu, gn * w.x, 0.0);
let di = V(gr, gu, gn, 0.0);
c = gh * w.y;
)";
                    return s + store_gates("d", "di") + store_gates("dr", "e");
                default:
                    s += mode == kTanh ? "let e = dh * (1.0 - w * w);\n" : "let e = select(0.0, dh, w > 0.0);\n";
                    return s + store_gates("d", "e");
                }
            }
            // product of one weight and one gate gradient
            std::string dot(const std::string &w, const std::string &e) const
            {
                return G == 1 ? w + " * " + e : G == 3 ? "dot(" + w + ".xyz, " + e + ".xyz)" : "dot(" + w + ", " + e + ")";
            }
            bool has_state() const { return mode == kLSTM; }      // forward c
            bool has_carry() const { return mode != kTanh && mode != kRelu; } // backward c

            // The recurrent weight as [k][unit][gate]. Adjacent invocations
            // compute adjacent units, so they read adjacent weights (with
            // units first this is up to 5x slower).
            Tensor pack(const Tensor &w_hh, bool backward) const
            {
                Tensor v = w_hh.view({G, H, H});
                v = backward ? v.permute({1, 2, 0}) : v.permute({2, 1, 0});
                if (G == 1)
                    return v.squeeze(-1).contiguous();
                if (G == 4)
                    return v.contiguous();
                Tensor p = at::empty({H, H, 4}, w_hh.options());
                p.narrow(2, 0, G).copy_(v);
                return p;
            }
            // Gate activations / gradients per row, [N, H, 4] or [N, H].
            std::vector<int64_t> gate_shape(int64_t N) const { return G == 1 ? std::vector<int64_t>{N, H} : std::vector<int64_t>{N, H, 4}; }
        };

        // One workgroup per batch element, all steps in one dispatch.
        // Forward: v is the hidden state, folded into a = W v. Backward: v
        // are the gate gradients of the step before (in processing order).
        // args: B, N, first step, steps, T.
        void run_sequence(const Cell &cell, Steps &st, bool backward, bool down, bool extra, std::vector<kernels::Operand> ops, const std::string &flags,
                          const std::string &body)
        {
            const int64_t H = cell.H, S = 256;
            int64_t lanes = 2;
            while (H * lanes * 2 <= S && lanes * 2 <= H)
                lanes *= 2;
            const int64_t KL = (H + lanes - 1) / lanes;
            if (st.packed && !st.table.defined())
                st.upload(ops[0].t.device());
            if (st.packed)
                ops.push_back({st.table, "of", "u32", false});
            const std::string VT = backward ? "V" : "f32", AT = backward ? "f32" : "V";
            const bool carry = backward ? cell.has_carry() : cell.has_state();

            auto source = [&]
            {
                std::string s = cell.head() + "const LANES = " + str(lanes) + "u;\nconst UNITS = " + str(S / lanes) + "u;\nconst KL = " + str(KL) + "u;\n" +
                                "var<workgroup> vw: array<" + VT + ", " + str(H) + ">;\nvar<workgroup> part: array<" + AT + ", " + str(S) + ">;\n" +
                                "@compute @workgroup_size(" + str(S) + R"()
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    if (b >= P.x0) { return; }
    let N = P.x1;
    let T = P.x4;
    let lane = lid / UNITS;
    let j = lid % UNITS;
    let owner = lane == 0u && j < H;
    if (owner) { vw[j] = v_ld(b, j, 0u); }
)" + (carry ? "    var c = 0.0;\n    if (owner) { c = c_ld(b, j, 0u); }\n" : "") +
                                "    for (var i = 0u; i < P.x3; i++) {\n        let t = " + (down ? "P.x2 - i" : "P.x2 + i") + ";\n" +
                                (st.packed ? std::string("        if (b >= of_ld(t, 1u, 0u)) { ") + (down ? "continue" : "break") + "; }\n        let row = of_ld(t, 0u, 0u) + b;\n"
                                           : std::string("        let row = t * P.x0 + b;\n"));
                // the first step of the sequence, in processing order
                if (extra)
                    s += down ? std::string("        let start = t + 1u == T") + (st.packed ? " || b >= of_ld(min(t + 1u, T - 1u), 1u, 0u)" : "") + ";\n"
                              : std::string("        let start = t == 0u;\n");
                s += "        workgroupBarrier();\n        var acc = " + AT + R"((0.0);
        if (j < H) {
            for (var k = lane * KL; k < min(H, (lane + 1u) * KL); k++) {
                acc += )" + (backward ? cell.dot("w_ld(k, j, 0u)", "vw[k]") : "w_ld(k, j, 0u) * vw[k]") + R"(;
            }
        }
        part[lid] = acc;
        workgroupBarrier();
        if (owner) {
            var a = acc;
            for (var l = 1u; l < LANES; l++) { a += part[lid + l * UNITS]; }
)" + (backward ? "" : "            let hp = vw[j];\n") + body + "            vw[j] = " + (backward ? "e" : "h") + R"(;
        }
    }
    if (owner) {
        v_st(b, j, 0u, vw[j]);
)" + (carry ? "        c_st(b, j, 0u, c);\n" : "") + "    }\n}\n";
                return s;
            };
            // Bounded work per dispatch (a long one would block the display).
            const int64_t chunk = std::max<int64_t>(16, (int64_t(1) << 25) / (H * H * cell.G));
            for (int64_t done = 0; done < st.T; done += chunk)
                kernels::run_shader(backward ? "rnn_sequence_backward" : "rnn_sequence", ops,
                                    {st.B, st.N, down ? st.T - 1 - done : done, std::min(chunk, st.T - done), st.T}, kernels::per_workgroup(st.B), source(),
                                    str(cell.mode) + "," + str(H) + "," + flags + (down ? "d" : "") + (st.packed ? "p" : ""));
        }

        // One dispatch per step. Rows are processed in groups of R; v is
        // [2, groups, H, R(, 4)], its halves alternately read and written.
        // args: row offset, rows of this step, N, half to read, groups, rows
        // of the step before (in processing order).
        // With `w`, the product is a separate GEMM into the operand pr (R is
        // 1): of v, or backward of the stored gate gradients `grads`.
        void run_steps(const Cell &cell, const Steps &st, bool backward, bool down, int64_t R, const std::vector<kernels::Operand> &ops,
                       const std::string &flags, const std::string &body, const Tensor &w = {}, const Tensor &v = {}, const Tensor &grads = {}, const Tensor &pr = {})
        {
            const int64_t H = cell.H, S = 128, groups = (st.B + R - 1) / R;
            int64_t lanes = 1;
            while (!w.defined() && (H * groups * lanes * 2 <= 32768 || lanes < 4) && lanes * 2 <= 32 && H / (lanes * 2) >= 8)
                lanes *= 2;
            const int64_t units = S / lanes, unit_groups = (H + units - 1) / units, KL = (H + lanes - 1) / lanes;
            const bool carry = backward ? cell.has_carry() : cell.has_state();
            const std::string AT = backward ? "f32" : "V";

            auto source = [&]
            {
                // Everything per row is unrolled: indexing these small
                // arrays with a variable costs 5x on some drivers. Forward
                // reads v as one vector over the rows, backward one gate
                // vector per row.
                std::string init, add, share, rows;
                for (int64_t r = 0; r < R; ++r)
                {
                    const std::string q = str(r), at = "(g * H + k) * " + str(R) + "u + " + q + "u", part = "part[lid" + (R > 1 ? " * R + " + q + "u" : "");
                    const std::string lane_of = R == 1 ? "" : std::string(".") + "xyzw"[r];
                    if (w.defined())
                        init += "    var acc0 = " + AT + "(0.0);\n    if (j < H && " + (backward ? "g < P.x5) { acc0 = pr_ld(g, j, 0u); }\n" : "g < P.x1) { acc0 = " + cell.gates("pr", "g") + "; }\n");
                    else
                        init += "    var acc" + q + " = " + AT + "(0.0);\n";
                    add += "            acc" + q + " += " + (backward ? cell.dot("w", "v_ld(P.x3, " + at + ", 0u)") : "w * v" + lane_of) + ";\n";
                    share += "    " + part + "] = acc" + q + ";\n";
                    rows += "    if (g * R + " + q + "u < P.x1) {\n        let b = g * R + " + q + "u;\n        let row = P.x0 + b;\n        var a = acc" + q + ";\n";
                    for (int64_t l = 1; l < lanes; ++l)
                        rows += "        a += " + part + " + " + str(l * units * R) + "u];\n";
                    rows += (carry ? "        var c = c_ld(b, j, 0u);\n" : "") +
                            (backward ? std::string("        let start = b >= P.x5;\n") : "        let hp = old" + lane_of + ";\n") + body +
                            (carry ? "        c_st(b, j, 0u, c);\n" : "") +
                            (backward && w.defined() ? "" : backward ? "        v_st(1u - P.x3, (g * H + j) * R + " + q + "u, 0u, e);\n" : "        out" + lane_of + " = h;\n") + "    }\n";
                }
                return cell.head() + "const UNITS = " + str(units) + "u;\nconst KL = " + str(KL) + "u;\nconst R = " + str(R) + "u;\n" +
                       (lanes > 1 ? "var<workgroup> part: array<" + AT + ", " + str(S * R) + ">;\n" : "") + "@compute @workgroup_size(" + str(S) + R"()
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let item = wid.x + wid.y * P.row;
    let g = item / )" + str(unit_groups) +
                       "u;\n    let j = (item % " + str(unit_groups) + R"(u) * UNITS + lid % UNITS;
    let lane = lid / UNITS;
    let N = P.x2;
    if (g >= P.x4) { return; }
)" + init + (w.defined() ? std::string() : std::string(R"(    if (j < H) {
        for (var k = lane * KL; k < min(H, (lane + 1u) * KL); k++) {
            let w = w_ld(k, j, 0u);
)") + (backward ? "" : "            let v = v_ld(P.x3, g, k);\n") + add + "        }\n    }\n") +
                       (lanes > 1 ? share + "    workgroupBarrier();\n" : "") + "    if (lane != 0u || j >= H) { return; }\n" +
                       (backward ? "" : "    let old = v_ld(P.x3, g, j);\n    var out = old;\n") + rows +
                       (backward ? "" : "    v_st(1u - P.x3, g, j, out);\n") + "}\n";
            };
            const std::string variant = str(cell.mode) + "," + str(H) + "," + str(R) + "," + str(lanes) + "," + flags + (w.defined() ? "m" : "");
            const std::string src = source();
            for (int64_t i = 0; i < st.T; ++i)
            {
                const int64_t t = down ? st.T - 1 - i : i, before = down ? t + 1 : t - 1, n = (st.bs[t] + R - 1) / R;
                if (w.defined() && !(backward && i == 0))
                {
                    const int64_t rows = backward ? std::min(st.bs[before], st.bs[t]) : st.bs[t];
                    Tensor out = pr.narrow(0, 0, rows);
                    if (backward)
                        at::mm_out(out, grads.narrow(0, st.off[before], rows), w);
                    else
                        at::mm_out(out, v.select(0, i % 2).narrow(0, 0, rows), w.t());
                }
                kernels::run_shader(backward ? "rnn_step_backward" : "rnn_step", ops,
                                    {st.off[t], st.bs[t], st.N, i % 2, n, i ? st.bs[before] : 0}, kernels::per_workgroup(n * unit_groups), src, variant);
            }
        }

        // --------------------------------------------------- layer kernels
        using Layer = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;

        // y, hy, cy, and with `save` the activations ws and previous states
        // pv ([N, H] h, for LSTM followed by [N, H] c). Everything float32.
        Layer rnn_layer(const Tensor &x, const Tensor &h0, const OptTensor &c0, const Tensor &w_ih, const Tensor &w_hh_, const OptTensor &b_ih_,
                        const OptTensor &b_hh_, IntArrayRef batch_sizes, int64_t mode, bool reverse, bool save)
        {
            NoAutocast no_autocast(kAutocast);
            Steps st(x, batch_sizes);
            const int64_t H = h0.size(1), N = st.N;
            Cell cell(mode, H);
            const auto opts = at::TensorOptions(at::kFloat).device(x.device());
            const Tensor w_hh = w_hh_.contiguous(), b_ih = value(b_ih_), b_hh = value(b_hh_);
            const bool bias = b_ih.defined();

            // Input products of all steps, with the biases that don't depend
            // on the state (GRU's third hidden bias is behind the reset gate).
            Tensor rows = x.reshape({N, x.size(-1)}), xg, bh;
            if (bias)
            {
                Tensor b = mode == kGRU ? at::cat({b_ih.narrow(0, 0, 2 * H) + b_hh.narrow(0, 0, 2 * H), b_ih.narrow(0, 2 * H, H)}) : b_ih + b_hh;
                xg = at::addmm(b, rows, w_ih.t());
                bh = mode == kGRU ? b_hh.narrow(0, 2 * H, H) : Tensor();
            }
            else
                xg = at::mm(rows, w_ih.t());

            Tensor y = at::empty({N, H}, opts), hy, cy, ws, pv;
            std::vector<kernels::Operand> ops = {{{}, "w", cell.type(), false}, {xg.contiguous(), "xg", "f32", false}, {y, "y", "f32", true}};
            if (bh.defined())
                ops.push_back({bh, "bh", "f32", false});
            if (cell.has_state())
            {
                cy = c0->clone(at::MemoryFormat::Contiguous);
                ops.push_back({cy, "c", "f32", true});
            }
            if (save)
            {
                ws = at::empty(cell.gate_shape(N), opts);
                pv = at::empty({mode == kLSTM ? 2 * N : N, H}, opts);
                ops.push_back({ws, "ws", cell.type(), true});
                ops.push_back({pv, "pv", "f32", true});
            }
            const std::string body = cell.forward(save, bias), flags = std::string(bias ? "b" : "") + (save ? "s" : "");
            if (use_sequence(H) || !use_matmul(H, st.B))
                ops[0].t = cell.pack(w_hh, false);
            if (use_sequence(H))
            {
                hy = h0.clone(at::MemoryFormat::Contiguous);
                ops.push_back({hy, "v", "f32", true});
                run_sequence(cell, st, false, reverse, false, ops, flags, body);
            }
            else
            {
                const bool mm = use_matmul(H, st.B);
                const int64_t R = st.B >= 3 && !mm ? 4 : 1, groups = (st.B + R - 1) / R;
                Tensor h = h0, pr;
                if (st.B % R)
                    h = at::cat({h, at::zeros({groups * R - st.B, H}, opts)});
                Tensor v = at::empty(R == 1 ? std::vector<int64_t>{2, groups, H} : std::vector<int64_t>{2, groups, H, R}, opts);
                v.copy_(R == 1 ? h : h.reshape({groups, R, H}).transpose(1, 2));
                ops.push_back({v, "v", R == 1 ? "f32" : "vec4<f32>", true});
                if (mm)
                {
                    pr = at::empty({st.B, cell.G * H}, opts);
                    ops[0] = {pr, "pr", "f32", false};
                }
                run_steps(cell, st, false, reverse, R, ops, flags, body, mm ? w_hh : Tensor(), v, {}, pr);
                hy = (reverse ? st.first(y) : st.last(y)).clone();
            }
            auto shape = x.sizes().vec();
            shape.back() = H;
            auto none = [&](const Tensor &t)
            { return t.defined() ? t : at::empty({0}, opts); };
            return {y.view(shape), hy, none(cy), none(ws), none(pv)};
        }

        // Gradients of x, h0, c0, w_ih, w_hh, b_ih, b_hh (those in mask).
        using LayerGrads = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>;
        LayerGrads rnn_layer_backward(const Tensor &x, const Tensor &w_ih, const Tensor &w_hh_, const Tensor &ws, const Tensor &pv, const OptTensor &gy_,
                                      const OptTensor &ghy_, const OptTensor &gcy_, IntArrayRef batch_sizes, int64_t mode, bool reverse, std::array<bool, 7> mask)
        {
            NoAutocast no_autocast(kAutocast);
            Steps st(x, batch_sizes);
            const int64_t N = st.N, H = pv.size(1), B = st.B;
            Cell cell(mode, H);
            const auto opts = at::TensorOptions(at::kFloat).device(x.device());
            const Tensor w_hh = w_hh_.contiguous(), gy = value(gy_), ghy = value(ghy_), gcy = value(gcy_);

            // (Tensors in one buffer share a binding: a stage has only 8.)
            Tensor both = at::empty({mode == kGRU ? 2 * N : N, cell.G * H}, opts), d = both.narrow(0, 0, N), dr = both.narrow(0, both.size(0) - N, N), c, gh;
            std::vector<kernels::Operand> ops = {{{}, "w", cell.type(), false}, {ws, "ws", cell.type(), false}, {d, "d", "f32", true}};
            if (mode == kLSTM || mode == kGRU)
                ops.push_back({pv, "pv", "f32", false});
            if (mode == kGRU)
                ops.push_back({dr, "dr", "f32", true});
            const bool with_hy = ghy.defined() && mode != kGRU;
            if (with_hy)
                gh = ghy;
            if (cell.has_carry())
            {
                // LSTM: the gradient of c. GRU: the part of h's gradient that
                // bypasses the gates, which can start with hy's.
                const Tensor &init = mode == kLSTM ? gcy : ghy;
                c = init.defined() ? init.clone(at::MemoryFormat::Contiguous) : at::zeros({B, H}, opts);
                if (with_hy)
                {
                    Tensor t = at::cat({c, ghy});
                    c = t.narrow(0, 0, B);
                    gh = t.narrow(0, B, B);
                }
                ops.push_back({c, "c", "f32", true});
            }
            if (gy.defined())
                ops.push_back({gy.reshape({N, H}), "gy", "f32", false});
            if (with_hy)
                ops.push_back({gh, "gh", "f32", false});
            const std::string body = std::string("var dh = a") + (gy.defined() ? " + gy_ld(row, j, 0u)" : "") + ";\n" +
                                     (with_hy ? "if (start) { dh += gh_ld(b, j, 0u); }\n" : "") + cell.backward();
            const std::string flags = std::string(gy.defined() ? "y" : "") + (with_hy ? "h" : "");
            if (use_sequence(H) || !use_matmul(H, B))
                ops[0].t = cell.pack(w_hh, true);
            if (use_sequence(H))
            {
                ops.push_back({at::zeros(cell.gate_shape(B), opts), "v", cell.type(), true});
                run_sequence(cell, st, true, !reverse, with_hy, ops, flags, body);
            }
            else if (use_matmul(H, B))
            {
                Tensor pr = at::empty({B, H}, opts);
                ops[0] = {pr, "pr", "f32", false};
                run_steps(cell, st, true, !reverse, 1, ops, flags, body, w_hh, {}, dr, pr);
            }
            else
            {
                const int64_t R = B >= 3 ? 4 : 1, groups = (B + R - 1) / R;
                auto shape = cell.gate_shape(groups * H * R);
                shape[1] = groups * H * R;
                shape[0] = 2;
                ops.push_back({at::zeros(shape, opts), "v", cell.type(), true});
                run_steps(cell, st, true, !reverse, R, ops, flags, body);
            }

            LayerGrads g;
            if (mask[0])
                std::get<0>(g) = at::mm(d, w_ih).view(x.sizes());
            if (mask[1])
            {
                Tensor d0 = reverse ? st.last(dr) : st.first(dr);
                std::get<1>(g) = mode == kGRU ? at::addmm(c, d0, w_hh) : at::mm(d0, w_hh);
            }
            if (mask[2] && mode == kLSTM)
                std::get<2>(g) = c;
            if (mask[3])
                std::get<3>(g) = at::mm(d.t(), x.reshape({N, x.size(-1)}));
            if (mask[4])
                std::get<4>(g) = at::mm(dr.t(), pv.narrow(0, 0, N));
            if (mask[5])
                std::get<5>(g) = d.sum(0);
            if (mask[6])
                std::get<6>(g) = mode != kGRU && mask[5] ? std::get<5>(g) : dr.sum(0);
            return g;
        }

        // Shapes only, for FakeTensor (torch.compile).
        Layer rnn_layer_meta(const Tensor &x, const Tensor &h0, const OptTensor &, const Tensor &, const Tensor &, const OptTensor &, const OptTensor &,
                             IntArrayRef batch_sizes, int64_t mode, bool, bool save)
        {
            Steps st(x, batch_sizes);
            Cell cell(mode, h0.size(1));
            const auto opts = x.options().dtype(at::kFloat);
            auto shape = x.sizes().vec();
            shape.back() = cell.H;
            auto none = at::empty({0}, opts);
            return {at::empty(shape, opts), at::empty({st.B, cell.H}, opts), mode == kLSTM ? at::empty({st.B, cell.H}, opts) : none,
                    save ? at::empty(cell.gate_shape(st.N), opts) : none, save ? at::empty({mode == kLSTM ? 2 * st.N : st.N, cell.H}, opts) : none};
        }
        LayerGrads rnn_layer_backward_meta(const Tensor &x, const Tensor &w_ih, const Tensor &w_hh, const Tensor &, const Tensor &pv, const OptTensor &,
                                           const OptTensor &, const OptTensor &, IntArrayRef batch_sizes, int64_t mode, bool, std::array<bool, 7> mask)
        {
            Steps st(x, batch_sizes);
            const int64_t H = pv.size(1), G = gates_of(mode);
            const auto opts = x.options().dtype(at::kFloat);
            auto make = [&](int k, IntArrayRef s)
            { return mask[k] ? at::empty(s, opts) : Tensor(); };
            return {make(0, x.sizes()), make(1, {st.B, H}), mode == kLSTM ? make(2, {st.B, H}) : Tensor(), make(3, w_ih.sizes()), make(4, w_hh.sizes()),
                    make(5, {G * H}), make(6, {G * H})};
        }

        // ------------------------------------------------------- autograd
        Layer call_layer(const Tensor &x, const Tensor &h0, const OptTensor &c0, const Tensor &w_ih, const Tensor &w_hh, const OptTensor &b_ih,
                         const OptTensor &b_hh, IntArrayRef batch_sizes, int64_t mode, bool reverse, bool save)
        {
            static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("webgpu::_rnn_layer", "").typed<decltype(rnn_layer)>();
            return op.call(x, h0, c0, w_ih, w_hh, b_ih, b_hh, batch_sizes, mode, reverse, save);
        }
        OptTensor opt(const Tensor &t) { return t.defined() ? OptTensor(t) : std::nullopt; }

        // The layer from differentiable cells, for double backward.
        std::vector<Tensor> layer_from_cells(const std::vector<Tensor> &in, IntArrayRef batch_sizes, int64_t mode, bool reverse)
        {
            const Tensor &x = in[0], &w_ih = in[3], &w_hh = in[4];
            const OptTensor b_ih = opt(in[5]), b_hh = opt(in[6]);
            Steps st(x, batch_sizes);
            Tensor rows = x.reshape({st.N, x.size(-1)}), h = in[1], c = in[2];
            std::vector<Tensor> ys(st.T);
            for (int64_t i = 0; i < st.T; ++i)
            {
                const int64_t t = reverse ? st.T - 1 - i : i, n = st.bs[t];
                Tensor xt = rows.narrow(0, st.off[t], n), hn = h.narrow(0, 0, n), cn;
                if (mode == kLSTM)
                {
                    cn = c.narrow(0, 0, n);
                    std::tie(hn, cn) = at::lstm_cell(xt, {hn, cn}, w_ih, w_hh, b_ih, b_hh);
                    c = n < st.B ? at::cat({cn, c.narrow(0, n, st.B - n)}) : cn;
                }
                else
                    hn = mode == kGRU    ? at::gru_cell(xt, hn, w_ih, w_hh, b_ih, b_hh)
                         : mode == kTanh ? at::rnn_tanh_cell(xt, hn, w_ih, w_hh, b_ih, b_hh)
                                         : at::rnn_relu_cell(xt, hn, w_ih, w_hh, b_ih, b_hh);
                h = n < st.B ? at::cat({hn, h.narrow(0, n, st.B - n)}) : hn;
                ys[t] = hn;
            }
            auto shape = x.sizes().vec();
            shape.back() = h.size(1);
            std::vector<Tensor> out = {at::cat(ys).view(shape), h};
            if (mode == kLSTM)
                out.push_back(c);
            return out;
        }

        struct LayerFunction : torch::autograd::Function<LayerFunction>
        {
            using Ctx = torch::autograd::AutogradContext;
            using Vars = torch::autograd::variable_list;

            static Vars forward(Ctx *ctx, const Tensor &x, const Tensor &h0, const OptTensor &c0, const Tensor &w_ih, const Tensor &w_hh,
                                const OptTensor &b_ih, const OptTensor &b_hh, std::vector<int64_t> batch_sizes, int64_t mode, bool reverse)
            {
                at::AutoDispatchBelowADInplaceOrView guard;
                auto [y, hy, cy, ws, pv] = call_layer(x, h0, c0, w_ih, w_hh, b_ih, b_hh, batch_sizes, mode, reverse, true);
                ctx->save_for_backward({x, h0, value(c0), w_ih, w_hh, value(b_ih), value(b_hh), ws, pv});
                ctx->saved_data["batch_sizes"] = batch_sizes;
                ctx->saved_data["mode"] = mode;
                ctx->saved_data["reverse"] = reverse;
                ctx->set_materialize_grads(false);
                return mode == kLSTM ? Vars{y, hy, cy} : Vars{y, hy};
            }

            static Vars backward(Ctx *ctx, const Vars &grads)
            {
                NoAutocast no_autocast(kAutocast);
                Vars out(10);
                if (std::none_of(grads.begin(), grads.end(), [](const Tensor &g) { return g.defined(); }))
                    return out;
                const auto saved = ctx->get_saved_variables();
                const auto batch_sizes = ctx->saved_data["batch_sizes"].toIntVector();
                const int64_t mode = ctx->saved_data["mode"].toInt();
                const bool reverse = ctx->saved_data["reverse"].toBool();
                std::array<bool, 7> mask;
                for (size_t k = 0, edge = 0; k < 7; ++k) // (only defined inputs have an edge)
                    mask[k] = saved[k].defined() && ctx->needs_input_grad(edge++);

                if (at::GradMode::is_enabled())
                {
                    // create_graph: differentiate the cells. Fresh aliases
                    // keep paths between the inputs themselves out of it.
                    std::vector<Tensor> in(7), wrt, ys, gs;
                    for (size_t k = 0; k < 7; ++k)
                    {
                        in[k] = saved[k].defined() ? saved[k].view_as(saved[k]) : Tensor();
                        if (mask[k])
                            wrt.push_back(in[k]);
                    }
                    auto res = layer_from_cells(in, batch_sizes, mode, reverse);
                    for (size_t k = 0; k < res.size(); ++k)
                        if (grads[k].defined())
                        {
                            ys.push_back(res[k]);
                            gs.push_back(grads[k]);
                        }
                    auto g = torch::autograd::grad(ys, wrt, gs, /*retain_graph=*/true, /*create_graph=*/true, /*allow_unused=*/true);
                    for (size_t k = 0, n = 0; k < 7; ++k)
                        if (mask[k])
                            out[k] = g[n++];
                    return out;
                }
                static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("webgpu::_rnn_layer_backward", "").typed<decltype(rnn_layer_backward)>();
                auto g = op.call(saved[0], saved[3], saved[4], saved[7], saved[8], opt(grads[0]), opt(grads[1]), mode == kLSTM ? opt(grads[2]) : std::nullopt,
                                 batch_sizes, mode, reverse, mask);
                std::tie(out[0], out[1], out[2], out[3], out[4], out[5], out[6]) = g;
                return out;
            }
        };

        // ------------------------------------------------- aten overrides
        struct Args
        {
            const Tensor &input;
            IntArrayRef batch_sizes; // empty: input is [T, B, I] (or [B, T, I])
            const Tensor &h;
            Tensor c;
            TensorList params;
            bool bias;
            int64_t layers;
            double dropout;
            bool train, bidirectional, batch_first;
        };

        // Inside a torch.func transform, which C++ autograd functions don't
        // support. (The thread's functorch state outlives the transform, so
        // its presence says nothing.)
        bool in_functorch()
        {
            const auto &tls = at::functorch::functorchTLSAccessor();
            if (!tls)
                return false;
            try
            {
                tls->checkSupportsCppAutogradFunction();
                return false;
            }
            catch (const c10::Error &)
            {
                return true;
            }
        }

        // Whether the layer kernels cover these arguments; everything else
        // (including invalid ones) is left to the composite implementation.
        bool covered(const Args &a, int64_t mode)
        {
            if (forced_path() == Path::Composite || in_functorch())
                return false;
            std::vector<Tensor> ts = {a.input, a.h};
            if (mode == kLSTM)
                ts.push_back(a.c);
            ts.insert(ts.end(), a.params.begin(), a.params.end());
            for (const Tensor &t : ts)
                if (!is_webgpu(t) || t.layout() != at::kStrided || !at::isFloatingType(t.scalar_type()) || !wgsl::is_compute_dtype(t.scalar_type()) ||
                    t.unsafeGetTensorImpl()->has_symbolic_sizes_strides() || t.numel() == 0 || t.is_conj() || t.is_neg() ||
                    t._fw_grad(/*level=*/0).defined())
                    return false;
            const bool packed = !a.batch_sizes.empty();
            const int64_t dirs = a.bidirectional ? 2 : 1, per = a.bias ? 4 : 2, G = gates_of(mode);
            if (a.input.dim() != (packed ? 2 : 3) || a.h.dim() != 3 || a.layers < 1 || int64_t(a.params.size()) != a.layers * dirs * per)
                return false;
            const int64_t B = packed ? a.batch_sizes[0] : a.input.size(a.batch_first ? 0 : 1), H = a.h.size(2);
            const std::array<int64_t, 3> state = {a.layers * dirs, B, H};
            if (a.h.sizes() != IntArrayRef(state) || (mode == kLSTM && a.c.sizes() != IntArrayRef(state)))
                return false;
            for (int64_t k = 0; k < int64_t(a.params.size()); ++k)
            {
                const Tensor &p = a.params[k];
                const int64_t in = k / (dirs * per) == 0 ? a.input.size(-1) : dirs * H;
                const bool ok = k % per >= 2 ? p.dim() == 1 && p.size(0) == G * H : p.dim() == 2 && p.size(0) == G * H && p.size(1) == (k % per ? H : in);
                if (!ok)
                    return false;
            }
            if (packed)
            {
                int64_t rows = 0;
                for (size_t t = 0; t < a.batch_sizes.size(); ++t)
                {
                    if (a.batch_sizes[t] < 1 || (t && a.batch_sizes[t] > a.batch_sizes[t - 1]))
                        return false;
                    rows += a.batch_sizes[t];
                }
                if (rows != a.input.size(0))
                    return false;
            }
            // Gates of all steps are bound at once.
            const uint64_t N = a.input.numel() / a.input.size(-1);
            return N * (mode == kGRU ? 6 : 4) * H * 4 <= core::max_binding_size() && uint64_t(H) * H * 16 <= core::max_binding_size();
        }

        std::array<Tensor, 3> run_layers(const Args &a, int64_t mode)
        {
            // Under autocast the kernels still compute in float32; the
            // results have the dtype autocast would give them.
            constexpr auto dev = c10::DeviceType::PrivateUse1;
            const at::ScalarType dt = at::autocast::is_autocast_enabled(dev) ? at::autocast::get_autocast_dtype(dev) : a.input.scalar_type();
            NoAutocast no_autocast(kAutocast);
            auto f32 = [](const Tensor &t)
            { return t.to(at::kFloat); };

            Tensor x = f32(a.batch_first ? a.input.transpose(0, 1) : a.input), h = f32(a.h), c = mode == kLSTM ? f32(a.c) : Tensor();
            const int64_t dirs = a.bidirectional ? 2 : 1, per = a.bias ? 4 : 2;
            std::vector<Tensor> hs, cs;
            for (int64_t l = 0; l < a.layers; ++l)
            {
                std::vector<Tensor> ys;
                for (int64_t d = 0; d < dirs; ++d)
                {
                    const int64_t s = l * dirs + d;
                    auto param = [&](int64_t k)
                    { return k < per ? f32(a.params[s * per + k]) : Tensor(); };
                    auto [y, hy, cy, ws, pv] = call_layer(x, h.select(0, s), mode == kLSTM ? OptTensor(c.select(0, s)) : std::nullopt, param(0), param(1),
                                                          opt(param(2)), opt(param(3)), a.batch_sizes, mode, d == 1, false);
                    ys.push_back(y);
                    hs.push_back(hy);
                    cs.push_back(cy);
                }
                x = dirs == 2 ? at::cat(ys, -1) : ys[0];
                if (a.dropout != 0 && a.train && l + 1 < a.layers)
                    x = at::dropout(x, a.dropout, true);
            }
            if (a.batch_first)
                x = x.transpose(0, 1);
            return {x.to(dt), at::stack(hs).to(dt), mode == kLSTM ? at::stack(cs).to(dt) : Tensor()};
        }

        // Saves for backward when a gradient is needed.
        Layer rnn_layer_autograd(const Tensor &x, const Tensor &h0, const OptTensor &c0, const Tensor &w_ih, const Tensor &w_hh, const OptTensor &b_ih,
                                 const OptTensor &b_hh, IntArrayRef batch_sizes, int64_t mode, bool reverse, bool save)
        {
            const Tensor c = value(c0), bi = value(b_ih), bh = value(b_hh);
            const auto needs_grad = [](const Tensor &t)
            { return t.defined() && t.requires_grad(); };
            if (!at::GradMode::is_enabled() || !(needs_grad(x) || needs_grad(h0) || needs_grad(c) || needs_grad(w_ih) || needs_grad(w_hh) || needs_grad(bi) || needs_grad(bh)))
            {
                at::AutoDispatchBelowADInplaceOrView guard;
                return call_layer(x, h0, c0, w_ih, w_hh, b_ih, b_hh, batch_sizes, mode, reverse, save);
            }
            auto out = LayerFunction::apply(x, h0, opt(c), w_ih, w_hh, opt(bi), opt(bh), batch_sizes.vec(), mode, reverse);
            Tensor none = at::empty({0}, out[0].options());
            return {out[0], out[1], mode == kLSTM ? out[2] : none, none, none};
        }

        std::vector<int64_t> sizes_of(const Tensor &batch_sizes)
        {
            if (batch_sizes.dim() != 1 || batch_sizes.numel() == 0 || !batch_sizes.is_cpu() || batch_sizes.scalar_type() != at::kLong)
                return {};
            Tensor b = batch_sizes.contiguous();
            return {b.data_ptr<int64_t>(), b.data_ptr<int64_t>() + b.numel()};
        }

        std::tuple<Tensor, Tensor, Tensor> lstm_input(const Tensor &input, TensorList hx, TensorList params, bool bias, int64_t layers, double dropout,
                                                      bool train, bool bidirectional, bool batch_first)
        {
            if (hx.size() == 2)
            {
                const Args a{input, {}, hx[0], hx[1], params, bias, layers, dropout, train, bidirectional, batch_first};
                if (covered(a, kLSTM))
                {
                    auto r = run_layers(a, kLSTM);
                    return {r[0], r[1], r[2]};
                }
            }
            return at::native::lstm(input, hx, params, bias, layers, dropout, train, bidirectional, batch_first);
        }
        std::tuple<Tensor, Tensor, Tensor> lstm_data(const Tensor &data, const Tensor &batch_sizes, TensorList hx, TensorList params, bool bias,
                                                     int64_t layers, double dropout, bool train, bool bidirectional)
        {
            const auto sizes = sizes_of(batch_sizes);
            if (hx.size() == 2 && !sizes.empty())
            {
                const Args a{data, sizes, hx[0], hx[1], params, bias, layers, dropout, train, bidirectional, false};
                if (covered(a, kLSTM))
                {
                    auto r = run_layers(a, kLSTM);
                    return {r[0], r[1], r[2]};
                }
            }
            return at::native::lstm(data, batch_sizes, hx, params, bias, layers, dropout, train, bidirectional);
        }

        using InputFn = std::tuple<Tensor, Tensor>(const Tensor &, const Tensor &, TensorList, bool, int64_t, double, bool, bool, bool);
        using DataFn = std::tuple<Tensor, Tensor>(const Tensor &, const Tensor &, const Tensor &, TensorList, bool, int64_t, double, bool, bool);
        template <int64_t mode, InputFn *composite>
        std::tuple<Tensor, Tensor> rnn_input(const Tensor &input, const Tensor &hx, TensorList params, bool bias, int64_t layers, double dropout, bool train,
                                             bool bidirectional, bool batch_first)
        {
            const Args a{input, {}, hx, {}, params, bias, layers, dropout, train, bidirectional, batch_first};
            if (!covered(a, mode))
                return composite(input, hx, params, bias, layers, dropout, train, bidirectional, batch_first);
            auto r = run_layers(a, mode);
            return {r[0], r[1]};
        }
        template <int64_t mode, DataFn *composite>
        std::tuple<Tensor, Tensor> rnn_data(const Tensor &data, const Tensor &batch_sizes, const Tensor &hx, TensorList params, bool bias, int64_t layers,
                                            double dropout, bool train, bool bidirectional)
        {
            const auto sizes = sizes_of(batch_sizes);
            const Args a{data, sizes, hx, {}, params, bias, layers, dropout, train, bidirectional, false};
            if (sizes.empty() || !covered(a, mode))
                return composite(data, batch_sizes, hx, params, bias, layers, dropout, train, bidirectional);
            auto r = run_layers(a, mode);
            return {r[0], r[1]};
        }

        // The aten ops are composite: they run above autograd, so the same
        // functions serve both keys.
        void register_rnn(torch::Library &m)
        {
            m.impl("lstm.input", TORCH_FN(lstm_input));
            m.impl("lstm.data", TORCH_FN(lstm_data));
            m.impl("gru.input", TORCH_FN((rnn_input<kGRU, at::native::gru>)));
            m.impl("gru.data", TORCH_FN((rnn_data<kGRU, at::native::gru>)));
            m.impl("rnn_tanh.input", TORCH_FN((rnn_input<kTanh, at::native::rnn_tanh>)));
            m.impl("rnn_tanh.data", TORCH_FN((rnn_data<kTanh, at::native::rnn_tanh>)));
            m.impl("rnn_relu.input", TORCH_FN((rnn_input<kRelu, at::native::rnn_relu>)));
            m.impl("rnn_relu.data", TORCH_FN((rnn_data<kRelu, at::native::rnn_relu>)));
        }
    }

    TORCH_LIBRARY_FRAGMENT(webgpu, m)
    {
        m.def("_rnn_layer(Tensor x, Tensor h0, Tensor? c0, Tensor w_ih, Tensor w_hh, Tensor? b_ih, Tensor? b_hh, int[] batch_sizes, int mode, "
              "bool reverse, bool save) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
        m.def("_rnn_layer_backward(Tensor x, Tensor w_ih, Tensor w_hh, Tensor ws, Tensor pv, Tensor? gy, Tensor? ghy, Tensor? gcy, int[] batch_sizes, "
              "int mode, bool reverse, bool[7] mask) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    }
    TORCH_LIBRARY_IMPL(webgpu, PrivateUse1, m)
    {
        m.impl("_rnn_layer", TORCH_FN(rnn_layer));
        m.impl("_rnn_layer_backward", TORCH_FN(rnn_layer_backward));
    }
    TORCH_LIBRARY_IMPL(webgpu, Meta, m)
    {
        m.impl("_rnn_layer", TORCH_FN(rnn_layer_meta));
        m.impl("_rnn_layer_backward", TORCH_FN(rnn_layer_backward_meta));
    }
    TORCH_LIBRARY_IMPL(webgpu, AutogradPrivateUse1, m) { m.impl("_rnn_layer", TORCH_FN(rnn_layer_autograd)); }
    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) { register_rnn(m); }
    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) { register_rnn(m); }
}
