// LSTM / GRU cells (nn.LSTM, nn.GRU and the *Cell modules run through these)
// and weight normalization. Semantics and saved workspaces follow ATen's
// CUDA kernels (native/cuda/RNN.cu), which the autograd formulas expect.

#include <ATen/ATen.h>
#include <torch/library.h>

#include "kernels/math.h"
#include "kernels/shader_kit.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;
    using OptTensor = std::optional<Tensor>;

    namespace
    {
        constexpr uint32_t kWorkgroup = 64;

        // Kernels are float32; other dtypes (autocast) compute in float32.
        Tensor f32(const Tensor &t) { return t.to(at::kFloat); }
        Tensor f32(const OptTensor &t) { return t.has_value() && t->defined() ? t->to(at::kFloat) : Tensor(); }

        // Runs `body` for every (r, c) of a [B, H] state, with H as `H`.
        void run_cells(const char *label, int64_t batch, int64_t hidden, const std::vector<kernels::Operand> &ops, const std::string &body,
                       const std::string &variant = "")
        {
            if (batch * hidden == 0)
                return;
            kernels::run_shader(label, ops, {batch * hidden, hidden}, core::grid_1d(batch * hidden, kWorkgroup),
                                kernels::math_wgsl() + "@compute @workgroup_size(" + std::to_string(kWorkgroup) + R"()
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = gid.x + gid.y * P.row;
    if (at >= P.x0) { return; }
    let H = P.x1;
    let r = at / H;
    let c = at % H;
)" + body + "}\n",
                                variant);
        }

        // The four gates' inputs: input + hidden (+ biases).
        std::string gate(const std::string &k, bool bias)
        {
            const std::string at = "c + " + k + " * H";
            return "ig_ld(r, " + at + ", 0u) + hg_ld(r, " + at + ", 0u)" + (bias ? " + ib_ld(" + at + ", 0u, 0u) + hb_ld(" + at + ", 0u, 0u)" : "");
        }

        std::tuple<Tensor, Tensor, Tensor> lstm_cell_fn(const Tensor &input_gates, const Tensor &hidden_gates, const Tensor &cx,
                                                        const OptTensor &input_bias, const OptTensor &hidden_bias)
        {
            const int64_t B = cx.size(0), H = cx.size(1);
            Tensor ib = f32(input_bias), hb = f32(hidden_bias);
            const auto opts = f32(cx).options().memory_format(at::MemoryFormat::Contiguous);
            Tensor hy = at::empty({B, H}, opts), cy = at::empty({B, H}, opts), ws = at::empty({B, 4 * H}, opts);
            std::vector<kernels::Operand> ops = {{f32(input_gates), "ig", "f32", false}, {f32(hidden_gates), "hg", "f32", false},
                                                 {f32(cx), "cx", "f32", false},          {hy, "hy", "f32", true},
                                                 {cy, "cy", "f32", true},                {ws, "ws", "f32", true}};
            const bool bias = ib.defined();
            if (bias)
            {
                ops.push_back({ib, "ib", "f32", false});
                ops.push_back({hb, "hb", "f32", false});
            }
            run_cells("lstm_cell", B, H, ops,
                      "    let i = sigmoid_f(" + gate("0u", bias) + ");\n    let f = sigmoid_f(" + gate("1u", bias) + ");\n    let g = tanh_f(" +
                          gate("2u", bias) + ");\n    let o = sigmoid_f(" + gate("3u", bias) + R"();
    let y = f * cx_ld(r, c, 0u) + i * g;
    cy_st(r, c, 0u, y);
    hy_st(r, c, 0u, o * tanh_f(y));
    ws_st(r, c, 0u, i);
    ws_st(r, c + H, 0u, f);
    ws_st(r, c + 2u * H, 0u, g);
    ws_st(r, c + 3u * H, 0u, o);
)",
                      bias ? "b" : "");
            const auto dt = cx.scalar_type();
            return {hy.to(dt), cy.to(dt), ws.to(dt)};
        }

        // (gradient of the gates, of cx, of each bias)
        std::tuple<Tensor, Tensor, Tensor> lstm_cell_backward_fn(const OptTensor &grad_hy, const OptTensor &grad_cy, const Tensor &cx,
                                                                 const Tensor &cy, const Tensor &workspace, bool has_bias)
        {
            Tensor ghy = f32(grad_hy), gcy = f32(grad_cy);
            if (!ghy.defined() && !gcy.defined())
                return {};
            const int64_t B = cx.size(0), H = cx.size(1);
            const auto opts = f32(cx).options().memory_format(at::MemoryFormat::Contiguous);
            Tensor gates = at::empty({B, 4 * H}, opts), gcx = at::empty({B, H}, opts);
            std::vector<kernels::Operand> ops = {{f32(cx), "cx", "f32", false},
                                                 {f32(cy), "cy", "f32", false},
                                                 {f32(workspace), "ws", "f32", false},
                                                 {gates, "gg", "f32", true},
                                                 {gcx, "gx", "f32", true}};
            if (ghy.defined())
                ops.push_back({ghy, "gh", "f32", false});
            if (gcy.defined())
                ops.push_back({gcy, "gc", "f32", false});
            run_cells("lstm_cell_backward", B, H, ops,
                      std::string("    let gh = ") + (ghy.defined() ? "gh_ld(r, c, 0u)" : "0.0") + ";\n    let gc = " +
                          (gcy.defined() ? "gc_ld(r, c, 0u)" : "0.0") + R"(;
    let i = ws_ld(r, c, 0u);
    let f = ws_ld(r, c + H, 0u);
    let g = ws_ld(r, c + 2u * H, 0u);
    let o = ws_ld(r, c + 3u * H, 0u);
    let t = tanh_f(cy_ld(r, c, 0u));
    let y = gh * o * (1.0 - t * t) + gc;
    gg_st(r, c, 0u, y * g * (1.0 - i) * i);
    gg_st(r, c + H, 0u, y * cx_ld(r, c, 0u) * (1.0 - f) * f);
    gg_st(r, c + 2u * H, 0u, y * i * (1.0 - g * g));
    gg_st(r, c + 3u * H, 0u, gh * t * (1.0 - o) * o);
    gx_st(r, c, 0u, y * f);
)",
                      std::string(ghy.defined() ? "h" : "") + (gcy.defined() ? "c" : ""));
            const auto dt = cx.scalar_type();
            return {gates.to(dt), gcx.to(dt), has_bias ? gates.sum(0).to(dt) : Tensor()};
        }

        std::tuple<Tensor, Tensor> gru_cell_fn(const Tensor &input_gates, const Tensor &hidden_gates, const Tensor &hx,
                                               const OptTensor &input_bias, const OptTensor &hidden_bias)
        {
            const int64_t B = hx.size(0), H = hx.size(1);
            Tensor ib = f32(input_bias), hb = f32(hidden_bias);
            const auto opts = f32(hx).options().memory_format(at::MemoryFormat::Contiguous);
            Tensor hy = at::empty({B, H}, opts), ws = at::empty({B, 5 * H}, opts);
            std::vector<kernels::Operand> ops = {{f32(input_gates), "ig", "f32", false},
                                                 {f32(hidden_gates), "hg", "f32", false},
                                                 {f32(hx), "hx", "f32", false},
                                                 {hy, "hy", "f32", true},
                                                 {ws, "ws", "f32", true}};
            const bool bias = ib.defined();
            if (bias)
            {
                ops.push_back({ib, "ib", "f32", false});
                ops.push_back({hb, "hb", "f32", false});
            }
            run_cells("gru_cell", B, H, ops,
                      "    let z = sigmoid_f(" + gate("0u", bias) + ");\n    let u = sigmoid_f(" + gate("1u", bias) + ");\n" +
                          "    let hn = hg_ld(r, c + 2u * H, 0u)" + (bias ? " + hb_ld(c + 2u * H, 0u, 0u)" : "") +
                          ";\n    let n = tanh_f(ig_ld(r, c + 2u * H, 0u)" + (bias ? " + ib_ld(c + 2u * H, 0u, 0u)" : "") + R"( + z * hn);
    let h = hx_ld(r, c, 0u);
    hy_st(r, c, 0u, n + u * (h - n));
    ws_st(r, c, 0u, z);
    ws_st(r, c + H, 0u, u);
    ws_st(r, c + 2u * H, 0u, n);
    ws_st(r, c + 3u * H, 0u, h);
    ws_st(r, c + 4u * H, 0u, hn);
)",
                      bias ? "b" : "");
            const auto dt = hx.scalar_type();
            return {hy.to(dt), ws.to(dt)};
        }

        std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> gru_cell_backward_fn(const Tensor &grad_hy, const Tensor &workspace, bool has_bias)
        {
            const int64_t B = workspace.size(0), H = workspace.size(1) / 5;
            Tensor ghy = f32(grad_hy);
            const auto opts = ghy.options().memory_format(at::MemoryFormat::Contiguous);
            Tensor gi = at::empty({B, 3 * H}, opts), gh = at::empty({B, 3 * H}, opts), gx = at::empty({B, H}, opts);
            run_cells("gru_cell_backward", B, H,
                      {{ghy, "gy", "f32", false}, {f32(workspace), "ws", "f32", false}, {gi, "gi", "f32", true}, {gh, "gh", "f32", true},
                       {gx, "gx", "f32", true}},
                      R"(
    let g = gy_ld(r, c, 0u);
    let z = ws_ld(r, c, 0u);
    let u = ws_ld(r, c + H, 0u);
    let n = ws_ld(r, c + 2u * H, 0u);
    let h = ws_ld(r, c + 3u * H, 0u);
    let hn = ws_ld(r, c + 4u * H, 0u);
    let gu = g * (h - n) * (1.0 - u) * u;
    let gn = g * (1.0 - u) * (1.0 - n * n);
    let gz = gn * hn * (1.0 - z) * z;
    gx_st(r, c, 0u, g * u);
    gi_st(r, c, 0u, gz);
    gi_st(r, c + H, 0u, gu);
    gi_st(r, c + 2u * H, 0u, gn);
    gh_st(r, c, 0u, gz);
    gh_st(r, c + H, 0u, gu);
    gh_st(r, c + 2u * H, 0u, gn * z);
)");
            const auto dt = workspace.scalar_type();
            return {gi.to(dt), gh.to(dt), gx.to(dt), has_bias ? gi.sum(0).to(dt) : Tensor(), has_bias ? gh.sum(0).to(dt) : Tensor()};
        }

        // ---------------------------------------------------- weight norm
        // Sums over all dimensions but `dim`, keeping them.
        at::DimVector other_dims(const Tensor &t, int64_t dim)
        {
            at::DimVector d;
            for (int64_t k = 0; k < t.dim(); ++k)
                if (k != dim)
                    d.push_back(k);
            return d;
        }
        // w = v * (g / |v|), and |v|
        std::tuple<Tensor, Tensor> weight_norm_fn(const Tensor &v, const Tensor &g, int64_t dim)
        {
            Tensor norm = at::norm_except_dim(v, 2, dim);
            return {v * (g / norm), norm};
        }
        std::tuple<Tensor, Tensor> weight_norm_backward_fn(const Tensor &grad, const Tensor &v, const Tensor &g, const Tensor &norm, int64_t dim)
        {
            auto dims = other_dims(v, dim);
            Tensor grad_g = grad * v;
            if (!dims.empty())
                grad_g = grad_g.sum(dims, /*keepdim=*/true);
            grad_g = grad_g / norm;
            return {(grad - v * (grad_g / norm)) * (g / norm), grad_g};
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_thnn_fused_lstm_cell", TORCH_FN(lstm_cell_fn));
        m.impl("_thnn_fused_lstm_cell_backward_impl", TORCH_FN(lstm_cell_backward_fn));
        m.impl("_thnn_fused_gru_cell", TORCH_FN(gru_cell_fn));
        m.impl("_thnn_fused_gru_cell_backward", TORCH_FN(gru_cell_backward_fn));
        m.impl("_weight_norm_interface", TORCH_FN(weight_norm_fn));
        m.impl("_weight_norm_interface_backward", TORCH_FN(weight_norm_backward_fn));
    }
}
