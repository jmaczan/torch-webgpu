#pragma once
// 1-D complex FFTs over one dimension of a strided tensor.

#include <ATen/ATen.h>

namespace torch_webgpu::kernels
{
    // What the kernel reads: n complex values, n real ones, or the n / 2 + 1
    // non-redundant values of a Hermitian signal.
    enum class FftInput
    {
        Complex,
        Real,
        Hermitian,
    };

    // out = scale * DFT(in) along dimension `dim` (length n, sign -1 forward,
    // +1 backward). `in` and `out` agree in all other dimensions.
    //  - in: float32 (Real) or complex64
    //  - out: complex64 of any length <= n along dim (the leading outputs), or
    //    float32 (real parts)
    // `out` may be `in` itself (same layout) but not otherwise overlap it.
    void run_fft(const at::Tensor &in, const at::Tensor &out, int64_t dim, int64_t n, FftInput kind, bool forward, double scale);
}
