// quantile and nanquantile. ATen's version computes the ranks in float64,
// which would run on the CPU; here they are fixed-point int64 numbers.

#include <ATen/ATen.h>
#include <ATen/ops/nanquantile_native.h>
#include <ATen/ops/quantile_native.h>
#include <torch/library.h>

#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;

    namespace
    {
        // Differentiable: made of differentiable operators.
        Tensor quantile_impl(const Tensor &self, const Tensor &q, std::optional<int64_t> dim, bool keepdim, std::string_view mode, bool ignore_nan)
        {
            Tensor x = dim ? (self.dim() ? self.movedim(*dim, -1) : self.unsqueeze(0)) : self.flatten();
            x = std::get<0>(x.sort(-1));
            const int64_t n = x.size(-1);
            // The rank q * (n - 1), times 2^bits; q itself has 40 of them, or
            // fewer for more than 2^22 elements.
            int64_t bits = 40;
            while (n >= int64_t(1) << (62 - bits))
                --bits;
            const int64_t one = int64_t(1) << bits;
            const Tensor fixed = (q.detach().reshape({-1}) * static_cast<double>(one)).to(at::kLong);
            Tensor rank, last;
            if (ignore_nan)
            {
                last = (x.isnan().logical_not().sum(-1, true) - 1).clamp_min(0);
                rank = fixed * last;
            }
            else // (NaN sorts last)
                rank = at::where(x.isnan().any(-1, true), at::scalar_tensor((n - 1) * one, fixed.options()), fixed * (n - 1));
            const Tensor below = rank.bitwise_right_shift(bits), rest = rank.bitwise_and(one - 1);
            Tensor r;
            if (mode == "lower")
                r = x.gather(-1, below);
            else if (mode == "higher")
                r = x.gather(-1, below + rest.ne(0));
            else if (mode == "nearest") // ties to even
                r = x.gather(-1, below + rest.gt(one / 2).logical_or(rest.eq(one / 2).logical_and(below.bitwise_and(1).ne(0))));
            else
            {
                const Tensor low = x.gather(-1, below), high = x.gather(-1, below + rest.ne(0));
                Tensor weight = mode == "midpoint" ? at::full_like(low, 0.5) : rest.to(at::kFloat) / static_cast<double>(one);
                if (q.requires_grad() && mode == "linear") // adds 0 with the derivative of the rank
                    weight = weight + (q.reshape({-1}) - q.detach().reshape({-1})) * (ignore_nan ? last.to(at::kFloat) : at::full({}, n - 1, low.options()));
                r = low.lerp(high, weight);
            }
            // [..., q] -> [q, ...]
            r = r.movedim(-1, 0);
            if (keepdim && self.dim())
            {
                if (dim)
                    r = r.unsqueeze(at::maybe_wrap_dim(*dim, self.dim()) + 1);
                else
                {
                    std::vector<int64_t> shape(self.dim() + 1, 1);
                    shape[0] = r.size(0);
                    r = r.view(shape);
                }
            }
            return q.dim() ? r : r.squeeze(0);
        }

        bool quantile_ok(const Tensor &self, const Tensor &q, std::string_view mode)
        {
            return self.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat && self.numel() > 0 && q.dim() <= 1 && q.device() == self.device() &&
                   (mode == "linear" || mode == "lower" || mode == "higher" || mode == "midpoint" || mode == "nearest");
        }
        // (ATen's version handles the rest and reports errors)
        Tensor quantile_fn(const Tensor &self, const Tensor &q, std::optional<int64_t> dim, bool keepdim, std::string_view mode)
        {
            return quantile_ok(self, q, mode) ? quantile_impl(self, q, dim, keepdim, mode, false) : at::native::quantile(self, q, dim, keepdim, mode);
        }
        Tensor nanquantile_fn(const Tensor &self, const Tensor &q, std::optional<int64_t> dim, bool keepdim, std::string_view mode)
        {
            return quantile_ok(self, q, mode) ? quantile_impl(self, q, dim, keepdim, mode, true) : at::native::nanquantile(self, q, dim, keepdim, mode);
        }
        Tensor quantile_scalar_fn(const Tensor &self, double q, std::optional<int64_t> dim, bool keepdim, std::string_view mode)
        {
            TORCH_CHECK(q >= 0 && q <= 1, "quantile() q must be in the range [0, 1] but got ", q);
            return quantile_fn(self, at::scalar_tensor(q, self.options()), dim, keepdim, mode);
        }
        Tensor nanquantile_scalar_fn(const Tensor &self, double q, std::optional<int64_t> dim, bool keepdim, std::string_view mode)
        {
            TORCH_CHECK(q >= 0 && q <= 1, "quantile() q must be in the range [0, 1] but got ", q);
            return nanquantile_fn(self, at::scalar_tensor(q, self.options()), dim, keepdim, mode);
        }

        void register_all(torch::Library &m)
        {
            m.impl("quantile", TORCH_FN(quantile_fn));
            m.impl("quantile.scalar", TORCH_FN(quantile_scalar_fn));
            m.impl("nanquantile", TORCH_FN(nanquantile_fn));
            m.impl("nanquantile.scalar", TORCH_FN(nanquantile_scalar_fn));
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) { register_all(m); }
    // Autograd differentiates the operators inside.
    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) { register_all(m); }
}
