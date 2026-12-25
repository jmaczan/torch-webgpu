// Fake quantization (quantization-aware training): rounding to a grid and
// back, with fixed, observed and learned grids.

#include <ATen/ATen.h>
#include <ATen/ops/_fused_moving_avg_obs_fq_helper_ops.h>
#include <torch/library.h>

#include "kernels/shader_kit.h"
#include "ops/pointwise_common.h"

namespace torch_webgpu::ops
{
    namespace
    {
        using pw::Opts;

        // A float32 kernel over broadcast inputs x0, x1, ...
        Tensor pointwise(const char *name, const char *code, std::initializer_list<std::reference_wrapper<const Tensor>> inputs, at::ScalarType out,
                         std::vector<Scalar> scalars, std::vector<std::optional<CT>> input_cts = {})
        {
            Tensor r;
            at::TensorIteratorConfig config;
            config.set_check_mem_overlap(true).check_all_same_dtype(false).promote_inputs_to_common_dtype(false).declare_static_dtype_and_device(
                out, inputs.begin()->get().device());
            config.add_output(r);
            for (const Tensor &t : inputs)
                config.add_const_input(t);
            auto it = config.build();
            Opts o{.scalars = std::move(scalars), .input_cts = std::move(input_cts), .in_ct = CT::F32};
            o.scalar_ct = CT::F32;
            o.out_ct = out == at::kBool ? CT::Bool : CT::F32;
            TORCH_INTERNAL_ASSERT(pw::run(it, name, {code}, std::move(o)));
            return it.output(0);
        }

        void check_range(int64_t lo, int64_t hi) { TORCH_CHECK(lo <= hi, "`quant_min` should be less than or equal to `quant_max`."); }

        // (output, within the range). x2: the zero point; off where x3 is 0.
        std::tuple<Tensor, Tensor> fake_quantize(const Tensor &x, const Tensor &scale, const Tensor &zero_point, int64_t lo, int64_t hi,
                                                 const Tensor &enabled = Tensor())
        {
            check_range(lo, hi);
            const std::vector<Scalar> s{lo, hi};
            if (enabled.defined())
                return {pointwise("fake_quantize_on", "select(x0, (select(clamp(round(x0 * (1.0 / x1)) + x2, s0, s1), s0, isnan_f(x0)) - x2) * x1, x3 != 0.0)",
                                  {x, scale, zero_point, enabled}, x.scalar_type(), s),
                        pointwise("fake_quantize_mask_on", "let q = round(x0 * (1.0 / x1)) + x2; return x3 == 0.0 || (q >= s0 && q <= s1 && !isnan_f(x0));",
                                  {x, scale, zero_point, enabled}, at::kBool, s)};
            return {pointwise("fake_quantize", "(select(clamp(round(x0 * (1.0 / x1)) + x2, s0, s1), s0, isnan_f(x0)) - x2) * x1", {x, scale, zero_point},
                              x.scalar_type(), s),
                    pointwise("fake_quantize_mask", "let q = round(x0 * (1.0 / x1)) + x2; return q >= s0 && q <= s1 && !isnan_f(x0);", {x, scale, zero_point},
                              at::kBool, s)};
        }

        Tensor first(const Tensor &t) { return t.reshape({-1})[0]; }

        // Shapes a vector so that it broadcasts along `axis` of x.
        Tensor along(const Tensor &t, const Tensor &x, int64_t axis)
        {
            std::vector<int64_t> shape(x.dim(), 1);
            shape[axis] = -1;
            return t.reshape(shape);
        }
        void check_channels(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t axis)
        {
            TORCH_CHECK(axis >= 0 && axis < self.dim(), "`axis` must be between 0 and number of dimensions of input");
            TORCH_CHECK(scale.dim() == 1 && zero_point.dim() == 1 && scale.numel() == zero_point.numel() && scale.numel() == self.size(axis),
                        "dimensions of scale and zero-point are not consistent with input tensor");
        }

        std::tuple<Tensor, Tensor> fake_quantize_tensor_fn(const Tensor &self, double scale, int64_t zero_point, int64_t lo, int64_t hi)
        {
            TORCH_CHECK(zero_point >= lo && zero_point <= hi, "`zero_point` must be between `quant_min` and `quant_max`.");
            check_range(lo, hi);
            const std::vector<Scalar> s{lo, hi, scale, zero_point};
            return {pointwise("fake_quantize_s", "(select(clamp(round(x0 * (1.0 / s2)) + s3, s0, s1), s0, isnan_f(x0)) - s3) * s2", {self}, self.scalar_type(), s),
                    pointwise("fake_quantize_mask_s", "let q = round(x0 * (1.0 / s2)) + s3; return q >= s0 && q <= s1 && !isnan_f(x0);", {self}, at::kBool, s)};
        }
        std::tuple<Tensor, Tensor> fake_quantize_qparams_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, const Tensor &enabled,
                                                            int64_t lo, int64_t hi)
        {
            return fake_quantize(self, first(scale), first(zero_point), lo, hi, first(enabled));
        }
        std::tuple<Tensor, Tensor> fake_quantize_channel_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t axis,
                                                            int64_t lo, int64_t hi)
        {
            check_channels(self, scale, zero_point, axis);
            return fake_quantize(self, along(scale, self, axis), along(zero_point, self, axis), lo, hi);
        }

        // ------------------------------------------ learned scale and zero point
        const Tensor &checked(const Tensor &zero_point, int64_t lo, int64_t hi)
        {
            check_range(lo, hi);
            return zero_point;
        }
        // The zero point is a float; the per-tensor gradient rounds it
        // differently from the output (as on the CPU).
        const char *const kNearest = "clamp(round(x0), s0, s1)", *const kHalfUp = "trunc(clamp(x0 + 0.5, s0, s1))";
        Tensor rounded(const Tensor &zero_point, const char *code, int64_t lo, int64_t hi)
        {
            return pointwise(code == kNearest ? "zero_point" : "zero_point_half_up", code, {checked(zero_point, lo, hi)}, at::kFloat, {lo, hi});
        }

        Tensor learnable_tensor_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t lo, int64_t hi, double)
        {
            return std::get<0>(fake_quantize(self, first(scale), rounded(first(zero_point), kNearest, lo, hi), lo, hi));
        }
        Tensor learnable_channel_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t axis, int64_t lo, int64_t hi, double)
        {
            check_channels(self, scale, zero_point, axis);
            return std::get<0>(fake_quantize(self, along(scale, self, axis), along(rounded(zero_point, kNearest, lo, hi), self, axis), lo, hi));
        }

        std::tuple<Tensor, Tensor, Tensor> learnable_backward(const Tensor &grad, const Tensor &x, const Tensor &scale, const Tensor &zero_point,
                                                              std::optional<int64_t> axis, int64_t lo, int64_t hi, double factor)
        {
            const std::vector<Scalar> s{lo, hi};
            auto part = [&](const char *name, const char *code) { return pointwise(name, code, {grad, x, scale, zero_point}, at::kFloat, s); };
            const Tensor dx = pointwise("learnable_fq_dx", "let q = round(x1 * (1.0 / x2)) + x3; return select(0.0, x0, q >= s0 && q <= s1);",
                                        {grad, x, scale, zero_point}, x.scalar_type(), s);
            const Tensor ds = part("learnable_fq_ds", "let q = round(x1 * (1.0 / x2)) + x3; return x0 * select(select(((q - x3) * x2 - x1) * (1.0 / x2), s1 - x3, q > s1), s0 - x3, q < s0);");
            const Tensor dz = part("learnable_fq_dz", "let q = round(x1 * (1.0 / x2)) + x3; return select(-x0 * x2, 0.0, q >= s0 && q <= s1);");
            std::vector<int64_t> dims;
            for (int64_t d = 0; d < x.dim(); ++d)
                if (!axis || d != *axis)
                    dims.push_back(d);
            auto total = [&](const Tensor &t)
            {
                const Tensor r = dims.empty() ? t : t.sum(dims);
                return (axis ? r : r.unsqueeze(0)) * factor;
            };
            return {dx, total(ds), total(dz)};
        }
        std::tuple<Tensor, Tensor, Tensor> learnable_tensor_backward_fn(const Tensor &grad, const Tensor &x, const Tensor &scale, const Tensor &zero_point,
                                                                        int64_t lo, int64_t hi, double factor)
        {
            if (x.numel() == 0)
                return {x, scale, zero_point};
            return learnable_backward(grad, x, first(scale), rounded(first(zero_point), kHalfUp, lo, hi), std::nullopt, lo, hi, factor);
        }
        std::tuple<Tensor, Tensor, Tensor> learnable_channel_backward_fn(const Tensor &grad, const Tensor &x, const Tensor &scale, const Tensor &zero_point,
                                                                         int64_t axis, int64_t lo, int64_t hi, double factor)
        {
            check_channels(x, scale, zero_point, axis);
            if (x.numel() == 0)
                return {x, scale, zero_point};
            return learnable_backward(grad, x, along(scale, x, axis), along(rounded(zero_point, kNearest, lo, hi), x, axis), axis, lo, hi, factor);
        }

        // ---------------------------------------------- moving average observer
        // The first word of an integer flag as int32, without a kernel for
        // the usual int64.
        Tensor flag(const Tensor &t)
        {
            const Tensor v = t.reshape({-1});
            return v.scalar_type() == at::kLong ? v.view(at::kInt) : v.to(at::kInt);
        }

        std::tuple<Tensor, Tensor> observe_and_quantize_fn(const Tensor &self, const Tensor &observer_on, const Tensor &fake_quant_on, Tensor &running_min,
                                                           Tensor &running_max, Tensor &scale, Tensor &zero_point, double average, int64_t lo, int64_t hi,
                                                           int64_t axis, bool per_channel, bool symmetric)
        {
            const bool ok = self.scalar_type() == at::kFloat && self.numel() > 0 && self.dim() > 0 && (!per_channel || axis == 0) && running_min.dim() <= 1 &&
                            running_max.dim() <= 1 && scale.dim() == 1 && zero_point.dim() == 1 && running_min.scalar_type() == at::kFloat &&
                            running_max.scalar_type() == at::kFloat && scale.scalar_type() == at::kFloat && zero_point.scalar_type() == at::kInt &&
                            !observer_on.is_floating_point() && !fake_quant_on.is_floating_point() && observer_on.numel() > 0 && fake_quant_on.numel() > 0;
            if (!ok)
                return WEBGPU_FALLBACK0(_fused_moving_avg_obs_fq_helper)(self, observer_on, fake_quant_on, running_min, running_max, scale, zero_point, average,
                                                                         lo, hi, axis, per_channel, symmetric);
            const int64_t n = per_channel ? self.size(0) : 1;
            if (per_channel)
            {
                if (running_min.numel() != n || running_max.numel() != n)
                {
                    running_min.resize_({n}).fill_(std::numeric_limits<double>::infinity());
                    running_max.resize_({n}).fill_(-std::numeric_limits<double>::infinity());
                }
                if (scale.numel() != n || zero_point.numel() != n)
                {
                    scale.resize_({n}).fill_(1);
                    zero_point.resize_({n}).fill_(0);
                }
            }
            TORCH_CHECK(running_min.numel() == n && running_max.numel() == n && scale.numel() == n && zero_point.numel() == n,
                        "_fused_moving_avg_obs_fq_helper: the running range, scale and zero_point must have ", n, " elements");
            check_range(lo, hi);
            TORCH_CHECK(lo < hi, "In ChooseQuantizationParams, qmin should be less than qmax");
            // The flags are read by the shader: no waiting for the device.
            auto [mn, mx] = at::aminmax(per_channel ? self.flatten(1) : self.reshape({1, -1}), 1);
            const std::string body = "const AVERAGE = f32(" + std::to_string(average) + R"();
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x + id.y * P.row;
    if (c >= P.x0) { return; }
    var mn = lo_ld(c, 0u, 0u);
    var mx = hi_ld(c, 0u, 0u);
    if (observe_ld(0u, 0u, 0u) != 0) {
        // (infinite: nothing observed yet)
        let a = mn_ld(c, 0u, 0u);
        let b = mx_ld(c, 0u, 0u);
        if ((bitcast<u32>(mn) & 0x7fffffffu) == 0x7f800000u) { mn = a; } else { mn += AVERAGE * (a - mn); }
        if ((bitcast<u32>(mx) & 0x7fffffffu) == 0x7f800000u) { mx = b; } else { mx += AVERAGE * (b - mx); }
        lo_st(c, 0u, 0u, mn);
        hi_st(c, 0u, 0u, mx);
    }
    if (quantize_ld(0u, 0u, 0u) == 0) { return; }
    // ChooseQuantizationParams of ATen/native/quantized/cpu/QuantUtils.h.
    let qmin = f32(i32(P.x1) - 1073741824);
    let qmax = f32(i32(P.x2) - 1073741824);
    let symmetric = P.x3 != 0u && mn < 0.0 && mx > 0.0;
    if (symmetric) {
        let half = floor((qmax - qmin) * 0.5);
        let s = max(abs(mn / (half + 1.0)), abs(mx / half));
        mn = -s * (half + 1.0);
        mx = s * half;
    }
    mn = min(mn, 0.0);
    mx = max(mx, 0.0);
    var s = (mx - mn) / (qmax - qmin);
    if (s < 1.1754944e-38) { s = 0.1; } // (denormals count as 0)
    if (s < 6.1e-5) {
        let grow = 6.1e-5 / s;
        s = 6.1e-5;
        if (mn == 0.0) { mx = s * (qmax - qmin); } else if (mx == 0.0) { mn = -s * (qmax - qmin); } else { mn *= grow; mx *= grow; }
    }
    var z = 0.0;
    if (abs(qmin) - abs(mn / s) < abs(qmax) - abs(mx / s)) { z = qmin - mn / s; } else { z = qmax - mx / s; }
    if (symmetric) { z = (qmin + qmax) * 0.5; }
    scale_st(c, 0u, 0u, s);
    zero_st(c, 0u, 0u, i32(round(clamp(z, qmin, qmax))));
}
)";
            constexpr int64_t bias = int64_t(1) << 30; // (arguments are unsigned)
            TORCH_CHECK(lo >= -bias && hi < bias, "_fused_moving_avg_obs_fq_helper: the quantized range is too large");
            kernels::run_shader("moving_average_qparams",
                                {{mn, "mn", "f32", false},
                                 {mx, "mx", "f32", false},
                                 {flag(observer_on), "observe", "i32", false},
                                 {flag(fake_quant_on), "quantize", "i32", false},
                                 {running_min, "lo", "f32", true},
                                 {running_max, "hi", "f32", true},
                                 {scale, "scale", "f32", true},
                                 {zero_point, "zero", "i32", true}},
                                {n, lo + bias, hi + bias, symmetric}, core::grid_1d(n, 64), body, std::to_string(average));
            const Tensor enabled = first(fake_quant_on);
            if (per_channel)
                return fake_quantize(self, along(scale, self, 0), along(zero_point, self, 0), lo, hi, enabled);
            return fake_quantize(self, first(scale), first(zero_point), lo, hi, enabled);
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("fake_quantize_per_tensor_affine_cachemask", TORCH_FN(fake_quantize_tensor_fn));
        m.impl("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams", TORCH_FN(fake_quantize_qparams_fn));
        m.impl("fake_quantize_per_channel_affine_cachemask", TORCH_FN(fake_quantize_channel_fn));
        m.impl("_fake_quantize_learnable_per_tensor_affine", TORCH_FN(learnable_tensor_fn));
        m.impl("_fake_quantize_learnable_per_tensor_affine_backward", TORCH_FN(learnable_tensor_backward_fn));
        m.impl("_fake_quantize_learnable_per_channel_affine", TORCH_FN(learnable_channel_fn));
        m.impl("_fake_quantize_learnable_per_channel_affine_backward", TORCH_FN(learnable_channel_backward_fn));
        m.impl("_fused_moving_avg_obs_fq_helper", TORCH_FN(observe_and_quantize_fn));
    }
}
