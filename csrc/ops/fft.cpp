// _fft_c2c, _fft_r2c, _fft_c2r (the kernels behind torch.fft.*, stft and
// istft) and unfold_backward (istft's overlap-add).

#include <ATen/ATen.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>

#include "kernels/fft.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;
    using kernels::FftInput;

    namespace
    {
        // fft_norm_mode: 0 none, 1 by_root_n, 2 by_n.
        double fft_scale(int64_t normalization, int64_t n)
        {
            if (normalization == 0 || n == 0)
                return 1.0;
            return normalization == 1 ? 1.0 / std::sqrt(static_cast<double>(n)) : 1.0 / static_cast<double>(n);
        }

        Tensor plain(const Tensor &t) { return t.resolve_conj().resolve_neg(); }

        // Outputs are laid out as PyTorch's meta functions predict (compiled
        // graphs rely on the strides): like the MKL kernels, transformed
        // dimensions innermost and batch dimensions in the input's stride
        // order; contiguous in builds without MKL.
        Tensor fft_output(const Tensor &in, at::IntArrayRef sizes, at::IntArrayRef dims, bool sort_last, at::ScalarType dtype)
        {
            const auto opts = in.options().dtype(dtype).memory_format(at::MemoryFormat::Contiguous);
            if (!at::hasMKL() || c10::multiply_integers(sizes) == 0)
                return at::empty(sizes, opts);
            const int64_t nd = in.dim();
            auto by_stride = [&](int64_t a, int64_t b)
            { return in.stride(a) > in.stride(b); };
            std::vector<int64_t> d(dims.begin(), dims.end()), order;
            for (auto &v : d)
                v = at::maybe_wrap_dim(v, nd);
            for (int64_t k = 0; k < nd; ++k)
                if (std::find(d.begin(), d.end(), k) == d.end())
                    order.push_back(k);
            std::stable_sort(order.begin(), order.end(), by_stride);
            std::stable_sort(d.begin(), d.end() - (sort_last ? 0 : 1), by_stride);
            order.insert(order.end(), d.begin(), d.end());
            std::vector<int64_t> strides(nd);
            int64_t st = 1;
            for (int64_t k = nd - 1; k >= 0; --k)
            {
                strides[order[k]] = st;
                st *= sizes[order[k]];
            }
            return at::empty_strided(sizes, strides, in.options().dtype(dtype));
        }

        void c2c_dims(Tensor cur, const Tensor &out, at::IntArrayRef dims, bool forward, double scale)
        {
            for (size_t i = 0; i < dims.size(); ++i)
            {
                kernels::run_fft(cur, out, dims[i], out.size(dims[i]), FftInput::Complex, forward, i == 0 ? scale : 1.0);
                cur = out;
            }
        }

        Tensor fft_c2c_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, bool forward)
        {
            TORCH_CHECK(self.is_complex(), "_fft_c2c: expected a complex input");
            if (self.scalar_type() != at::kComplexFloat)
                return WEBGPU_FALLBACK0(_fft_c2c)(self, dim, normalization, forward);
            if (dim.empty())
                return self.clone();
            const auto dims = at::DimVector(dim);
            Tensor in = plain(self);
            int64_t n = 1;
            for (auto d : dims)
                n *= self.size(d);
            Tensor out = fft_output(self, self.sizes(), dims, true, at::kComplexFloat);
            c2c_dims(in, out, dims, forward, fft_scale(normalization, n));
            return out;
        }

        Tensor fft_r2c_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, bool onesided)
        {
            TORCH_CHECK(self.is_floating_point(), "_fft_r2c: expected a real input");
            if (self.scalar_type() != at::kFloat)
                return WEBGPU_FALLBACK0(_fft_r2c)(self, dim, normalization, onesided);
            Tensor in = plain(self);
            int64_t n = 1;
            for (auto d : dim)
                n *= self.size(d);
            const int64_t last = dim.back();
            auto shape = self.sizes().vec();
            if (onesided)
                shape[last] = shape[last] / 2 + 1;
            Tensor out = fft_output(self, shape, dim, false, at::kComplexFloat);
            kernels::run_fft(in, out, last, self.size(last), FftInput::Real, true, fft_scale(normalization, n));
            c2c_dims(out, out, dim.slice(0, dim.size() - 1), true, 1.0);
            return out;
        }

        Tensor fft_c2r_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, int64_t last_dim_size)
        {
            TORCH_CHECK(self.is_complex(), "_fft_c2r: expected a complex input");
            if (self.scalar_type() != at::kComplexFloat)
                return WEBGPU_FALLBACK0(_fft_c2r)(self, dim, normalization, last_dim_size);
            Tensor cur = plain(self);
            const int64_t last = dim.back();
            int64_t n = last_dim_size;
            for (size_t i = 0; i + 1 < dim.size(); ++i)
                n *= self.size(dim[i]);
            if (dim.size() > 1)
            {
                Tensor tmp = fft_output(self, self.sizes(), dim.slice(0, dim.size() - 1), true, at::kComplexFloat);
                c2c_dims(cur, tmp, dim.slice(0, dim.size() - 1), false, 1.0);
                cur = tmp;
            }
            auto shape = self.sizes().vec();
            shape[last] = last_dim_size;
            Tensor out = fft_output(dim.size() > 1 ? cur : self, shape, {last}, false, at::kFloat);
            kernels::run_fft(cur, out, last, last_dim_size, FftInput::Hermitian, false, fft_scale(normalization, n));
            return out;
        }

        Tensor &store_out(Tensor &out, const Tensor &r)
        {
            at::native::resize_output(out, r.sizes());
            out.copy_(r);
            return out;
        }
        Tensor &fft_c2c_out_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, bool forward, Tensor &out)
        {
            return store_out(out, fft_c2c_fn(self, dim, normalization, forward));
        }
        Tensor &fft_r2c_out_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, bool onesided, Tensor &out)
        {
            return store_out(out, fft_r2c_fn(self, dim, normalization, onesided));
        }
        Tensor &fft_c2r_out_fn(const Tensor &self, at::IntArrayRef dim, int64_t normalization, int64_t last_dim_size, Tensor &out)
        {
            return store_out(out, fft_c2r_fn(self, dim, normalization, last_dim_size));
        }

        // grad: self.unfold(dim, size, step)'s shape ([.., windows, .., size]);
        // windows are summed back into place.
        Tensor unfold_backward_fn(const Tensor &grad, at::IntArrayRef input_sizes, int64_t dim, int64_t size, int64_t step)
        {
            Tensor out = at::zeros(input_sizes, grad.options());
            if (input_sizes.empty())
                return out.add_(grad.reshape({}));
            dim = at::maybe_wrap_dim(dim, static_cast<int64_t>(input_sizes.size()));
            if (grad.numel() == 0)
                return out;
            const int64_t windows = grad.size(dim);
            Tensor g = grad.movedim(-1, dim + 1).flatten(dim, dim + 1); // [.., windows * size, ..]
            Tensor idx = (at::arange(windows, out.options().dtype(at::kLong)) * step).unsqueeze(1) +
                         at::arange(size, out.options().dtype(at::kLong));
            // Disjoint windows need no accumulation.
            return step >= size ? out.index_copy_(dim, idx.flatten(), g) : out.index_add_(dim, idx.flatten(), g);
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_fft_c2c", TORCH_FN(fft_c2c_fn));
        m.impl("_fft_c2c.out", TORCH_FN(fft_c2c_out_fn));
        m.impl("_fft_r2c", TORCH_FN(fft_r2c_fn));
        m.impl("_fft_r2c.out", TORCH_FN(fft_r2c_out_fn));
        m.impl("_fft_c2r", TORCH_FN(fft_c2r_fn));
        m.impl("_fft_c2r.out", TORCH_FN(fft_c2r_out_fn));
        m.impl("unfold_backward", TORCH_FN(unfold_backward_fn));
    }
}
