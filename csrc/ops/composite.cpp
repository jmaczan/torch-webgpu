// Ops built from other webgpu ops: bit shifts by operator, logit variants,
// matrix_exp, forward derivatives of glu, and the reparameterized gradient
// of gamma samples.

#include <ATen/ATen.h>
#include <torch/library.h>

#include "kernels/elementwise.h"
#include "kernels/math.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Scalar;
    using at::Tensor;
    using kernels::CT;

    namespace
    {
        // Integers only, as on CUDA (bitwise_*_shift raises for floats).
        template <typename B>
        Tensor shift(const Tensor &a, const B &b, bool left)
        {
            return left ? at::bitwise_left_shift(a, b) : at::bitwise_right_shift(a, b);
        }
        template <typename B, bool L>
        Tensor shift_fn(const Tensor &a, const B &b) { return shift(a, b, L); }
        template <typename B, bool L>
        Tensor &shift_inplace_fn(Tensor &a, const B &b) { return a.copy_(shift(a, b, L)); }

        Tensor &logit_out_fn(const Tensor &self, std::optional<double> eps, Tensor &out)
        {
            Tensor r = at::logit(self, eps);
            at::native::resize_output(out, r.sizes());
            return out.copy_(r);
        }
        Tensor &logit_inplace_fn(Tensor &self, std::optional<double> eps) { return self.copy_(at::logit(self, eps)); }

        // Sums of input[k, ...] weighted by each row of coefficients.
        Tensor linear_combination_fn(const Tensor &input, const Tensor &coefficients)
        {
            TORCH_CHECK(input.dim() > 0 && input.numel() > 0, "Empty tensor not supported");
            auto sizes = input.sizes().vec();
            sizes[0] = coefficients.size(0);
            // (PyTorch passes CPU coefficients unless the input is on CUDA)
            if (input.is_complex() && !coefficients.is_complex())
                return at::view_as_complex(linear_combination_fn(at::view_as_real(input), coefficients));
            return at::mm(coefficients.to(input.device()), input.reshape({input.size(0), -1})).view(sizes);
        }
        Tensor &linear_combination_out_fn(const Tensor &input, const Tensor &coefficients, Tensor &out)
        {
            Tensor r = linear_combination_fn(input, coefficients);
            at::native::resize_output(out, r.sizes());
            return out.copy_(r);
        }
        // Scaling and squaring with the degree-12 Taylor polynomial, which is
        // exact in float32 up to a 1-norm of 1.46 (Bader, Blanes, Casas).
        // (at::native's version calls its CPU helpers directly.)
        Tensor matrix_exp_fn(const Tensor &a_)
        {
            if (!elementwise_dtypes_ok({a_}))
                return WEBGPU_FALLBACK0(linalg_matrix_exp)(a_);
            TORCH_CHECK(a_.dim() >= 2 && a_.size(-1) == a_.size(-2),
                        "linalg.matrix_exp: A must be batches of square matrices, but they are ", a_.size(-2), " by ", a_.size(-1), " matrices");
            if (a_.numel() == 0)
                return a_.clone();
            Tensor a = a_.is_complex() ? a_.resolve_conj() : a_.to(at::kFloat);
            const int64_t n = a.size(-1);
            Tensor norm = a.abs().sum(-2).amax(-1);
            Tensor squarings = (norm / 1.461661507209034).log2().ceil().nan_to_num(0.0, 0.0, 0.0).clamp(0, 64);
            a = a * at::exp2(-squarings).unsqueeze(-1).unsqueeze(-1);
            Tensor a2 = at::matmul(a, a), a3 = at::matmul(a2, a), a4 = at::matmul(a2, a2);
            Tensor powers = at::stack({at::eye(n, a.options()).expand_as(a), a, a2, a3, a4});
            // Rows: the parts of the polynomial in 1..a^3 multiplied by
            // a^8, a^4 and 1; the first one includes a^12 = a^8 a^4.
            Tensor c = at::zeros({3, 5}, at::TensorOptions(at::kFloat));
            double f = 1;
            for (int k = 0; k <= 12; ++k)
            {
                f = k ? f / k : 1;
                const int row = k == 12 ? 0 : 2 - k / 4, col = k == 12 ? 4 : k % 4;
                c.data_ptr<float>()[row * 5 + col] = static_cast<float>(f);
            }
            Tensor parts = linear_combination_fn(powers, c);
            Tensor x = at::matmul(parts.select(0, 0), a4) + parts.select(0, 1);
            x = at::matmul(x, a4) + parts.select(0, 2);
            const int64_t most = static_cast<int64_t>(squarings.max().item<float>());
            for (int64_t k = 0; k < most; ++k)
                x = at::where((squarings > k).unsqueeze(-1).unsqueeze(-1), at::matmul(x, x), x);
            return x.to(a_.scalar_type());
        }

        Tensor glu_jvp_fn(const Tensor &glu, const Tensor &x, const Tensor &dx, int64_t dim)
        {
            const int64_t n = x.size(dim) / 2;
            Tensor sb = at::sigmoid(x.narrow(dim, n, n));
            return dx.narrow(dim, 0, n) * sb + glu * dx.narrow(dim, n, n) * (1 - sb);
        }

        // d sample / d alpha for sample ~ Gamma(alpha): the approximations
        // of ATen/native/Distributions.h (standard_gamma_grad_one).
        const std::string &gamma_grad_wgsl()
        {
            static const std::string s = R"(
fn gamma_grad(a: f32, x: f32) -> f32 {
    if (x < 0.8) {
        // Taylor series. The powers of x cancel: cdf / pdf = x e^x * series.
        var numer = 1.0;
        var denom = a;
        var s1 = 1.0 / a;
        var s2 = s1 * s1;
        for (var i = 1u; i <= 5u; i++) {
            numer *= -x / f32(i);
            denom += 1.0;
            s1 += numer / denom;
            s2 += numer / (denom * denom);
        }
        if (x <= 0.0) { return 0.0; }
        return -x * exp(x) * ((log(x) - digamma_f(a)) * s1 - s2);
    }
    if (a > 8.0) {
        // Rice saddle point expansion
        let r = x / a;
        if (0.9 <= r && r <= 1.1) {
            let ia = 1.0 / a;
            // numer_1 * numer_2 / (1244160 a^4), powers of a divided out
            let n1 = 288.0 + ia * (24.0 + ia);
            let n2 = 1440.0 - 720.0 * r * r + 3600.0 * r + ia * (318.0 * r - 65.0 * r * r + 107.0);
            return n1 * n2 / 1244160.0;
        }
        let d = sqrt(8.0 * a);
        let l = log(r);
        let t2 = d / (a - x);
        let t3 = pow(x - a - a * l, -1.5);
        let t23 = select(t2 + t3, t2 - t3, x < a);
        let t1 = l * t23 - sqrt(2.0 / a) * (a + x) / ((a - x) * (a - x));
        let stirling = 1.0 + 1.0 / (12.0 * a) * (1.0 + 1.0 / (24.0 * a));
        return -stirling * x * t1 / d;
    }
    // Bivariate rational approximation
    let u = log(x / a);
    let v = log(a);
    let p = vec4<f32>(0.16009398, -0.094634809, 0.025146376, -0.0030648343) +
            u * (vec4<f32>(0.53487893, 0.1298071, 0.065735949, -0.0015649758) +
                 u * vec4<f32>(0.040121004, -0.0065914022, -0.0026286047, -0.0013441777));
    let q = vec4<f32>(1.0, 0.32668115, 0.10406089, 0.0014179084) +
            u * (vec4<f32>(0.16639465, 0.020070113, -0.0035938915, -0.00058392623) +
                 u * vec4<f32>(0.017050642, -0.0021309326, 0.00085092367, -1.5247877e-07));
    let w = vec4<f32>(1.0, v, v * v, v * v * v);
    return exp(dot(p, w) / dot(q, w));
}
)";
            return s;
        }
        Tensor standard_gamma_grad_fn(const Tensor &self, const Tensor &output)
        {
            if (!gpu_dtypes_ok({self, output}))
                return WEBGPU_FALLBACK0(_standard_gamma_grad)(self, output);
            Tensor out;
            auto iter = at::TensorIteratorConfig()
                            .add_owned_output(out)
                            .add_const_input(self)
                            .add_const_input(output)
                            .promote_inputs_to_common_dtype(true)
                            .cast_common_dtype_to_outputs(true)
                            .build();
            kernels::ElementwiseOp op;
            op.name = "standard_gamma_grad";
            op.code = "gamma_grad(x0, x1)";
            op.math = true;
            op.special = {"digamma_f"};
            op.static_helpers = &gamma_grad_wgsl();
            kernels::run_elementwise(iter, op);
            return iter.output();
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("__lshift__.Scalar", TORCH_FN((shift_fn<Scalar, true>)));
        m.impl("__lshift__.Tensor", TORCH_FN((shift_fn<Tensor, true>)));
        m.impl("__rshift__.Scalar", TORCH_FN((shift_fn<Scalar, false>)));
        m.impl("__rshift__.Tensor", TORCH_FN((shift_fn<Tensor, false>)));
        m.impl("__ilshift__.Scalar", TORCH_FN((shift_inplace_fn<Scalar, true>)));
        m.impl("__ilshift__.Tensor", TORCH_FN((shift_inplace_fn<Tensor, true>)));
        m.impl("__irshift__.Scalar", TORCH_FN((shift_inplace_fn<Scalar, false>)));
        m.impl("__irshift__.Tensor", TORCH_FN((shift_inplace_fn<Tensor, false>)));
        m.impl("logit.out", TORCH_FN(logit_out_fn));
        m.impl("logit_", TORCH_FN(logit_inplace_fn));
        m.impl("_compute_linear_combination", TORCH_FN(linear_combination_fn));
        m.impl("_compute_linear_combination.out", TORCH_FN(linear_combination_out_fn));
        m.impl("linalg_matrix_exp", TORCH_FN(matrix_exp_fn));
        m.impl("glu_jvp", TORCH_FN(glu_jvp_fn));
        m.impl("_standard_gamma_grad", TORCH_FN(standard_gamma_grad_fn));
    }
}
