#pragma once
// Helpers for small hand-written kernels over a few float32, int32 or
// complex64 tensors.

#include <ATen/ATen.h>

#include <string>
#include <vector>

#include "core/kernel.h"

namespace torch_webgpu::kernels
{
    struct Operand
    {
        at::Tensor t;
        const char *name;
        const char *type; // f32, i32, u32, c64 (vec2<f32>), or vec4<f32> (see run_shader)
        bool written;
    };

    // Runs `body` with every operand accessible through
    //   <name>_ld(b, i, j) and, if written, <name>_st(b, i, j, value).
    // Operands have 1 to 3 dimensions [b, i, j] with any strides and may
    // share buffers. args are P.x0, P.x1, ...; P.row is the grid's row stride
    // (invocations per y for grid_1d, workgroups per y for per_workgroup).
    // A vec4<f32> operand has a contiguous last dimension of 4, addressed as
    // one element ([b, i, j] are the dimensions before it); it can't share
    // its buffer with other operands.
    // The pipeline is cached by label, variant and binding layout: anything
    // else that changes the body must be part of `variant`.
    void run_shader(const char *label, const std::vector<Operand> &ops, const std::vector<int64_t> &args, const core::Grid &grid,
                    const std::string &body, const std::string &variant = "");

    // One workgroup per item: item = wid.x + wid.y * P.row.
    core::Grid per_workgroup(int64_t items);
}
