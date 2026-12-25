// Connectionist temporal classification loss (_ctc_loss and its backward).
//
// The forward-backward recursions are sequential in time, so each sequence
// of the batch gets one workgroup that walks all time steps with a barrier
// after each: one dispatch for the whole batch. log(0) is a large negative
// number inside the kernels (fast-math drivers mishandle infinities in
// arithmetic) and -inf in the tensors, as in ATen.

#include <ATen/ATen.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>

#include "kernels/shader_kit.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;

    namespace
    {
        const char *kCommon = R"(
const WG = 256u;
const NEG = -1e30f;
fn lse2(a: f32, b: f32) -> f32 {
    let m = max(a, b);
    return m + log(exp(max(a - m, -100.0)) + exp(max(b - m, -100.0)));
}
fn lse3(a: f32, b: f32, c: f32) -> f32 {
    let m = max(a, max(b, c));
    return m + log(exp(max(a - m, -100.0)) + exp(max(b - m, -100.0)) + exp(max(c - m, -100.0)));
}
fn is_zero(x: f32) -> bool { return x < 0.5 * NEG; }
// Class at position s of the target with blanks around every label.
fn label(b: u32, s: u32) -> u32 {
    if ((s & 1u) == 0u) { return P.x2; }
    return u32(tg_ld(u32(ln_ld(b, 2u, 0u)) + (s >> 1u) * P.x3, 0u, 0u));
}
fn logp(t: u32, b: u32, s: u32) -> f32 { return max(lp_ld(t, b, label(b, s)), NEG); }
)";

        struct Ctc
        {
            Tensor lp, targets, lengths; // [T, N, C], int32 flat, int32 [N, 3]: input length, target length, first target
            int64_t T, N, C, S, stride;
        };

        Ctc prepare(const Tensor &log_probs, const Tensor &targets, at::IntArrayRef il, at::IntArrayRef tl, int64_t blank)
        {
            Ctc c;
            c.T = log_probs.size(0);
            c.N = log_probs.size(1);
            c.C = log_probs.size(2);
            TORCH_CHECK(c.N > 0 || log_probs.numel() == 0, "log_probs tensor must not be empty");
            TORCH_CHECK(0 <= blank && blank < c.C, "blank must be in label range");
            TORCH_CHECK(static_cast<int64_t>(il.size()) == c.N && static_cast<int64_t>(tl.size()) == c.N,
                        "input_lengths and target_lengths must be of size batch_size");
            TORCH_CHECK(targets.dim() == 1 || targets.dim() == 2, "targets must be 1- or 2-dimensional");
            const bool flat = targets.dim() == 1;
            Tensor t = flat ? targets : targets.contiguous();
            Tensor info = at::empty({c.N, 3}, at::TensorOptions(at::kInt));
            int32_t *p = info.data_ptr<int32_t>();
            int64_t longest = 0, pos = 0;
            for (int64_t b = 0; b < c.N; ++b)
            {
                TORCH_CHECK(il[b] >= 0, "Expected input_lengths to have value at least ", 0, ", but got value ", il[b]);
                TORCH_CHECK(il[b] <= c.T, "Expected input_lengths to have value at most ", c.T, ", but got value ", il[b]);
                TORCH_CHECK(tl[b] >= 0, "Expected target_lengths to have value at least ", 0, ", but got value ", tl[b]);
                TORCH_CHECK(flat || tl[b] <= targets.size(1), "Expected tensor to have size at least ", tl[b],
                            " at dimension 1, but got size ", flat ? 0 : targets.size(1), " for argument #2 'targets'");
                p[b * 3] = static_cast<int32_t>(il[b]);
                p[b * 3 + 1] = static_cast<int32_t>(tl[b]);
                p[b * 3 + 2] = static_cast<int32_t>(flat ? pos : b * targets.size(1));
                pos += tl[b];
                longest = std::max(longest, tl[b]);
            }
            TORCH_CHECK(!flat || targets.numel() >= pos, "Expected tensor to have size at least ", pos, " at dimension 0, but got size ",
                        targets.numel(), " for argument #2 'targets'");
            c.lp = log_probs.to(at::kFloat);
            c.targets = t.reshape({-1}).to(at::kInt);
            if (c.targets.numel() == 0)
                c.targets = at::zeros({1}, c.targets.options());
            c.stride = 1;
            c.lengths = info.to(log_probs.device());
            c.S = 2 * longest + 1;
            return c;
        }

        std::tuple<Tensor, Tensor> ctc_loss_fn(const Tensor &log_probs, const Tensor &targets, at::IntArrayRef input_lengths,
                                               at::IntArrayRef target_lengths, int64_t blank, bool /*zero_infinity*/)
        {
            Ctc c = prepare(log_probs, targets, input_lengths, target_lengths, blank);
            const auto opts = c.lp.options().memory_format(at::MemoryFormat::Contiguous);
            Tensor nll = at::zeros({c.N}, c.lp.options()), alpha = at::empty({c.N, c.T, c.S}, opts);
            if (c.N > 0 && c.T > 0)
                kernels::run_shader("ctc_loss",
                                    {{c.lp, "lp", "f32", false},
                                     {c.targets, "tg", "i32", false},
                                     {c.lengths, "ln", "i32", false},
                                     {alpha, "al", "f32", true},
                                     {nll, "nl", "f32", true}},
                                    {c.T, c.S, blank, c.stride, 0x7F800000}, kernels::per_workgroup(c.N), std::string(kCommon) + R"(
fn alpha(b: u32, t: u32, s: u32) -> f32 { return max(al_ld(b, t, s), NEG); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    let il = u32(ln_ld(b, 0u, 0u));
    let tl = u32(ln_ld(b, 1u, 0u));
    let inf = P.x4;
    for (var t = 0u; t < P.x0; t++) {
        for (var s = lid; s < P.x1; s += WG) {
            var v = NEG;
            if (t < il && s < 2u * tl + 1u) {
                if (t == 0u) {
                    if (s < 2u) { v = logp(0u, b, s); }
                } else {
                    let x0 = alpha(b, t - 1u, s);
                    var x1 = NEG;
                    var x2 = NEG;
                    if (s > 0u) { x1 = alpha(b, t - 1u, s - 1u); }
                    if (s > 1u && (s & 1u) == 1u && label(b, s) != label(b, s - 2u)) { x2 = alpha(b, t - 1u, s - 2u); }
                    v = lse3(x0, x1, x2) + logp(t, b, s);
                }
            }
            if (is_zero(v)) { v = bitcast<f32>(inf | 0x80000000u); }
            al_st(b, t, s, v);
        }
        storageBarrier();
    }
    if (lid == 0u) {
        var l = NEG;
        if (il == 0u) {
            if (tl == 0u) { l = 0.0; }
        } else {
            l = alpha(b, il - 1u, 2u * tl);
            if (tl > 0u) { l = lse2(l, alpha(b, il - 1u, 2u * tl - 1u)); }
        }
        var r = -l;
        if (is_zero(l)) { r = bitcast<f32>(inf); }
        nl_st(b, 0u, 0u, r);
    }
}
)");
            else
                for (int64_t b = 0; b < c.N; ++b)
                    if (target_lengths[b] > 0)
                        nll.select(0, b).fill_(std::numeric_limits<double>::infinity());
            return {nll.to(log_probs.scalar_type()), alpha.to(log_probs.scalar_type())};
        }

        Tensor ctc_loss_backward_fn(const Tensor &grad, const Tensor &log_probs, const Tensor &targets, at::IntArrayRef input_lengths,
                                    at::IntArrayRef target_lengths, const Tensor &nll_, const Tensor &log_alpha, int64_t blank, bool zero_infinity)
        {
            Ctc c = prepare(log_probs, targets, input_lengths, target_lengths, blank);
            if (log_probs.numel() == 0)
                return at::zeros_like(log_probs);
            const auto opts = c.lp.options().memory_format(at::MemoryFormat::Contiguous);
            c.S = log_alpha.size(2);
            Tensor nll = nll_.to(at::kFloat);
            // The probability of being at position s at time t, and the class
            // of each position. beta only keeps two time steps.
            Tensor post = at::empty({c.N, c.T, c.S}, opts), beta = at::empty({c.N, 2, c.S}, opts);
            Tensor labels = at::empty({c.N, c.S}, opts.dtype(at::kInt));
            kernels::run_shader("ctc_loss_backward",
                                {{c.lp, "lp", "f32", false},
                                 {c.targets, "tg", "i32", false},
                                 {c.lengths, "ln", "i32", false},
                                 {log_alpha.to(at::kFloat), "al", "f32", false},
                                 {nll, "nl", "f32", false},
                                 {beta, "be", "f32", true},
                                 {post, "po", "f32", true},
                                 {labels, "lb", "i32", true}},
                                {c.T, c.S, blank, c.stride}, kernels::per_workgroup(c.N), std::string(kCommon) + R"(
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    let il = u32(ln_ld(b, 0u, 0u));
    let n = 2u * u32(ln_ld(b, 1u, 0u)) + 1u;
    let nll = nl_ld(b, 0u, 0u);
    for (var s = lid; s < P.x1; s += WG) {
        var l = P.x2;
        if (s < n) { l = label(b, s); }
        lb_st(b, s, 0u, i32(l));
    }
    for (var k = 0u; k < P.x0; k++) {
        let t = P.x0 - 1u - k;
        for (var s = lid; s < P.x1; s += WG) {
            var v = NEG;
            var p = 0.0;
            if (t < il && s < n) {
                if (t == il - 1u) {
                    if (s + 2u >= n) { v = 0.0; }
                } else {
                    let row = (k + 1u) & 1u;
                    var x1 = NEG;
                    var x2 = NEG;
                    let x0 = be_ld(b, row, s) + logp(t + 1u, b, s);
                    if (s + 1u < n) { x1 = be_ld(b, row, s + 1u) + logp(t + 1u, b, s + 1u); }
                    if (s + 2u < n && (s & 1u) == 1u && label(b, s) != label(b, s + 2u)) {
                        x2 = be_ld(b, row, s + 2u) + logp(t + 1u, b, s + 2u);
                    }
                    v = max(lse3(x0, x1, x2), NEG);
                }
                let a = max(al_ld(b, t, s), NEG);
                if (!is_zero(a) && !is_zero(v) && nll < 1e29) { p = exp(a + v + nll); }
            }
            be_st(b, k & 1u, s, v);
            po_st(b, t, s, p);
        }
        storageBarrier();
    }
}
)");
            Tensor g = at::zeros({c.N, c.T, c.C}, opts);
            g.scatter_add_(2, labels.to(at::kLong).unsqueeze(1).expand({c.N, c.T, c.S}), post);
            g = g * -grad.to(at::kFloat).view({c.N, 1, 1});
            if (!zero_infinity)
                g = at::where(nll.isinf().view({c.N, 1, 1}), at::scalar_tensor(std::numeric_limits<double>::quiet_NaN(), g.options()), g);
            return g.permute({1, 0, 2}).contiguous().to(log_probs.scalar_type());
        }

        std::vector<int64_t> lengths(const Tensor &t)
        {
            Tensor c = t.to(at::Device(at::kCPU), at::kLong).contiguous();
            return {c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel()};
        }
        std::tuple<Tensor, Tensor> ctc_loss_tensor_fn(const Tensor &lp, const Tensor &targets, const Tensor &il, const Tensor &tl, int64_t blank,
                                                      bool zero_infinity)
        {
            return at::_ctc_loss(lp, targets, lengths(il), lengths(tl), blank, zero_infinity);
        }
        Tensor ctc_loss_backward_tensor_fn(const Tensor &grad, const Tensor &lp, const Tensor &targets, const Tensor &il, const Tensor &tl,
                                           const Tensor &nll, const Tensor &alpha, int64_t blank, bool zero_infinity)
        {
            return at::_ctc_loss_backward(grad, lp, targets, lengths(il), lengths(tl), nll, alpha, blank, zero_infinity);
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_ctc_loss", TORCH_FN(ctc_loss_fn));
        m.impl("_ctc_loss.Tensor", TORCH_FN(ctc_loss_tensor_fn));
        m.impl("_ctc_loss_backward", TORCH_FN(ctc_loss_backward_fn));
        m.impl("_ctc_loss_backward.Tensor", TORCH_FN(ctc_loss_backward_tensor_fn));
    }
}
