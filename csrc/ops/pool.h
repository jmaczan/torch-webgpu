#pragma once
#include <ATen/ATen.h>

namespace torch_webgpu::ops
{
    // The adjoint of summing over sliding windows, the core of the average
    // pooling backwards: grad has the spatial output sizes in its last
    // in.size() dimensions, the result has `in`. Each input position sums the
    // outputs whose window covers it, so the cost doesn't depend on how far
    // windows reach past the input.
    at::Tensor window_sum_adjoint(at::Tensor grad, at::IntArrayRef in, at::IntArrayRef kernel, at::IntArrayRef stride,
                                  at::IntArrayRef padding);
}
