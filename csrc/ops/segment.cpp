// segment_reduce, fake quantization and out= variants of reductions: composed
// from operators with kernels.

#include <ATen/ATen.h>
#include <torch/library.h>

#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;
    using OptTensor = std::optional<Tensor>;

    namespace
    {
        // ------------------------------------------------ segment_reduce
        struct Segments
        {
            int64_t batch, count;       // segments per row of `lengths`
            Tensor lengths, ids;        // [batch * count]; segment of each element [batch * n]
            std::vector<int64_t> shape; // of the result
        };
        // nullopt: the segments don't cover the data (allowed if `unsafe`).
        std::optional<Segments> segments(const Tensor &data, const OptTensor &lengths, const OptTensor &offsets, int64_t axis, bool unsafe)
        {
            const bool has_lengths = lengths.has_value() && lengths->defined();
            TORCH_CHECK(has_lengths || (offsets.has_value() && offsets->defined()), "segment_reduce(): Either lengths or offsets must be defined.");
            const Tensor l = has_lengths ? lengths->to(at::kLong) : offsets->to(at::kLong).diff(1, -1);
            axis = at::maybe_wrap_dim(axis, data.dim());
            TORCH_CHECK(axis == l.dim() - 1, "segment_reduce(): Expected axis to be the last dimension of ", has_lengths ? "lengths" : "offsets",
                        " but got ", axis, ".");
            TORCH_CHECK(data.dim() >= l.dim(), "segment_reduce(): Expected data.dim() >= lengths.dim()");
            for (int64_t d = 0; d < axis; ++d)
                TORCH_CHECK(data.size(d) == l.size(d), "segment_reduce(): Expected data and lengths to match in dimension ", d);
            Segments s;
            s.batch = c10::multiply_integers(data.sizes().slice(0, axis));
            s.count = l.size(axis);
            s.lengths = l.reshape({-1});
            s.shape = data.sizes().vec();
            s.shape[axis] = s.count;
            const int64_t n = data.size(axis);
            if (l.numel() > 0 && !(l.sum(-1) == n).all().item<bool>())
            {
                TORCH_CHECK(unsafe, "segment_reduce(): Expected all rows of lengths along axis to sum to data.size(lengths.dim()-1) when !unsafe.");
                return std::nullopt;
            }
            s.ids = at::repeat_interleave(s.lengths);
            return s;
        }
        // [batch, n, rest...] -> [batch * n, rest (flattened)]
        Tensor rows(const Tensor &t, int64_t n) { return t.reshape({n, n ? t.numel() / n : 0}); }

        bool simple_reduce(std::string_view r) { return r == "sum" || r == "mean" || r == "max" || r == "min" || r == "prod"; }

        Tensor segment_reduce_fn(const Tensor &data, std::string_view reduce, const OptTensor &lengths, const OptTensor &indices,
                                 const OptTensor &offsets, int64_t axis, bool unsafe, const std::optional<at::Scalar> &initial)
        {
            std::optional<Segments> s;
            const bool ok = simple_reduce(reduce) && gpu_dtypes_ok({data}) && data.is_floating_point() && data.numel() > 0 &&
                            !(indices.has_value() && indices->defined());
            if (ok)
                s = segments(data, lengths, offsets, axis, unsafe);
            if (!s)
                return WEBGPU_FALLBACK0(segment_reduce)(data, reduce, lengths, indices, offsets, axis, unsafe, initial);
            const Tensor x = rows(data, s->ids.size(0)).to(at::kFloat);
            const std::vector<int64_t> flat{s->batch * s->count, x.size(1)};
            constexpr double inf = std::numeric_limits<double>::infinity();
            const double none = reduce == "max" ? -inf : reduce == "min" ? inf : reduce == "prod" ? 1.0 : 0.0;
            Tensor out = at::full(flat, initial ? initial->toDouble() : none, x.options());
            if (reduce == "sum" || reduce == "mean")
            {
                out.index_add_(0, s->ids, x);
                if (reduce == "mean")
                {
                    const Tensor count = s->lengths.unsqueeze(1);
                    out = at::where(count > 0, out / count, at::scalar_tensor(initial ? initial->toDouble() : std::nan(""), x.options()));
                }
            }
            else
                out.scatter_reduce_(0, s->ids.unsqueeze(1).expand_as(x), x, reduce == "max" ? "amax" : reduce == "min" ? "amin" : "prod", true);
            return out.view(s->shape).to(data.scalar_type());
        }

        Tensor segment_reduce_backward_fn(const Tensor &grad, const Tensor &output, const Tensor &data, std::string_view reduce,
                                          const OptTensor &lengths, const OptTensor &offsets, int64_t axis, const std::optional<at::Scalar> &initial)
        {
            std::optional<Segments> s;
            if (simple_reduce(reduce) && gpu_dtypes_ok({data, grad}) && data.numel() > 0)
                s = segments(data, lengths, offsets, axis, true);
            if (!s)
                return WEBGPU_FALLBACK0(_segment_reduce_backward)(grad, output, data, reduce, lengths, offsets, axis, initial);
            const int64_t n = s->ids.size(0), total = s->batch * s->count;
            const Tensor x = rows(data, n).to(at::kFloat);
            const Tensor g = rows(grad, total).to(at::kFloat).index_select(0, s->ids);
            Tensor r = g;
            if (reduce == "mean")
                r = g / s->lengths.index_select(0, s->ids).unsqueeze(1);
            else if (reduce != "sum")
            {
                const Tensor out = rows(output, total).to(at::kFloat);
                auto per_segment = [&](const Tensor &v) { return at::zeros({total, x.size(1)}, x.options()).index_add_(0, s->ids, v); };
                if (reduce == "prod")
                {
                    // Of a segment with one zero, only that zero has a gradient.
                    const Tensor zero = x == 0, zeros = per_segment(zero.to(at::kFloat)).index_select(0, s->ids);
                    Tensor others = at::full({total, x.size(1)}, initial ? initial->toDouble() : 1.0, x.options());
                    others.scatter_reduce_(0, s->ids.unsqueeze(1).expand_as(x), x.masked_fill(zero, 1), "prod", true);
                    others = others.index_select(0, s->ids);
                    r = g * at::where(zeros == 0, others / x, at::where(zero.logical_and(zeros == 1), others, at::scalar_tensor(0.0, x.options())));
                }
                else
                {
                    // Equal extrema share it.
                    const Tensor hit = (x == out.index_select(0, s->ids)).logical_or(x.isnan()).to(at::kFloat);
                    // (a segment whose extremum is the initial value has none)
                    r = g * hit / per_segment(hit).clamp_min_(1).index_select(0, s->ids);
                }
            }
            return r.view(data.sizes()).to(data.scalar_type());
        }

        // --------------------------------------------- fake quantization
        // (rounded to the grid and back, within the quantized range)
        std::tuple<Tensor, Tensor> fake_quantize(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t lo, int64_t hi)
        {
            TORCH_CHECK(lo <= hi, "`quant_min` should be less than or equal to `quant_max`.");
            const Tensor x = self.to(at::kFloat), s = scale.to(at::kFloat), z = zero_point.to(at::kFloat);
            const Tensor q = (x * s.reciprocal()).round().add_(z);
            return {q.clamp(lo, hi).sub_(z).mul_(s).to(self.scalar_type()), q.ge(lo).logical_and_(q.le(hi))};
        }
        std::tuple<Tensor, Tensor> fake_quantize_tensor_fn(const Tensor &self, double scale, int64_t zero_point, int64_t lo, int64_t hi)
        {
            TORCH_CHECK(zero_point >= lo && zero_point <= hi, "`zero_point` must be between `quant_min` and `quant_max`.");
            const auto o = self.options().dtype(at::kFloat);
            return fake_quantize(self, at::scalar_tensor(scale, o), at::scalar_tensor(zero_point, o), lo, hi);
        }
        std::tuple<Tensor, Tensor> fake_quantize_qparams_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, const Tensor &enabled,
                                                            int64_t lo, int64_t hi)
        {
            auto [out, mask] = fake_quantize(self, scale.reshape({-1})[0], zero_point.reshape({-1})[0], lo, hi);
            const Tensor off = enabled.reshape({-1})[0].eq(0);
            return {at::where(off, self, out), mask.logical_or(off)};
        }
        std::tuple<Tensor, Tensor> fake_quantize_channel_fn(const Tensor &self, const Tensor &scale, const Tensor &zero_point, int64_t axis,
                                                            int64_t lo, int64_t hi)
        {
            TORCH_CHECK(axis >= 0 && axis < self.dim(), "`axis` must be between 0 and number of dimensions of input");
            TORCH_CHECK(scale.dim() == 1 && zero_point.dim() == 1 && scale.numel() == zero_point.numel() && scale.numel() == self.size(axis),
                        "dimensions of scale and zero-point are not consistent with input tensor");
            std::vector<int64_t> shape(self.dim(), 1);
            shape[axis] = -1;
            return fake_quantize(self, scale.view(shape), zero_point.view(shape), lo, hi);
        }

        // ------------------------------------------- out= of reductions
        Tensor &into(const Tensor &r, Tensor &out)
        {
            TORCH_CHECK(at::canCast(r.scalar_type(), out.scalar_type()), "result type ", r.scalar_type(), " can't be cast to the desired output type ",
                        out.scalar_type());
            at::native::resize_output(out, r.sizes());
            return out.copy_(r);
        }
        Tensor &bool_into(const Tensor &r, const char *op, Tensor &out)
        {
            TORCH_CHECK(out.scalar_type() == at::kBool || out.scalar_type() == at::kByte, op, " only supports bool tensor for result, got: ",
                        out.scalar_type());
            return into(r, out);
        }
        Tensor &all_dim_out(const Tensor &self, int64_t dim, bool keepdim, Tensor &out) { return bool_into(self.all(dim, keepdim), "all", out); }
        Tensor &any_dim_out(const Tensor &self, int64_t dim, bool keepdim, Tensor &out) { return bool_into(self.any(dim, keepdim), "any", out); }
        Tensor &all_out(const Tensor &self, Tensor &out) { return bool_into(self.all(), "all", out); }
        Tensor &any_out(const Tensor &self, Tensor &out) { return bool_into(self.any(), "any", out); }
        Tensor &max_out(const Tensor &self, Tensor &out) { return into(self.max(), out); }
        Tensor &min_out(const Tensor &self, Tensor &out) { return into(self.min(), out); }
        Tensor &nansum_out(const Tensor &self, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dtype, Tensor &out)
        {
            return into(self.nansum(dim, keepdim, dtype ? dtype : out.scalar_type()), out);
        }
        Tensor &prod_out(const Tensor &self, int64_t dim, bool keepdim, std::optional<at::ScalarType> dtype, Tensor &out)
        {
            return into(self.prod(dim, keepdim, dtype ? dtype : out.scalar_type()), out);
        }
        Tensor &var_out(const Tensor &self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar> &correction, bool keepdim, Tensor &out)
        {
            return into(self.var(dim, correction, keepdim), out);
        }
        Tensor &std_out(const Tensor &self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar> &correction, bool keepdim, Tensor &out)
        {
            return into(self.std(dim, correction, keepdim), out);
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("segment_reduce", TORCH_FN(segment_reduce_fn));
        m.impl("_segment_reduce_backward", TORCH_FN(segment_reduce_backward_fn));
        m.impl("fake_quantize_per_tensor_affine_cachemask", TORCH_FN(fake_quantize_tensor_fn));
        m.impl("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams", TORCH_FN(fake_quantize_qparams_fn));
        m.impl("fake_quantize_per_channel_affine_cachemask", TORCH_FN(fake_quantize_channel_fn));
        m.impl("all.out", TORCH_FN(all_dim_out));
        m.impl("any.out", TORCH_FN(any_dim_out));
        m.impl("all.all_out", TORCH_FN(all_out));
        m.impl("any.all_out", TORCH_FN(any_out));
        m.impl("max.unary_out", TORCH_FN(max_out));
        m.impl("min.unary_out", TORCH_FN(min_out));
        m.impl("nansum.out", TORCH_FN(nansum_out));
        m.impl("prod.int_out", TORCH_FN(prod_out));
        m.impl("var.correction_out", TORCH_FN(var_out));
        m.impl("std.correction_out", TORCH_FN(std_out));
    }
}
