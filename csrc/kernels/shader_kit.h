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
        const char *type; // f32, i32, u32 or c64 (vec2<f32>)
        bool written;
    };

    // Runs `body` with every operand accessible through
    //   <name>_ld(b, i, j) and, if written, <name>_st(b, i, j, value).
    // Operands have 1 to 3 dimensions [b, i, j] with any strides and may
    // share buffers. args are P.x0, P.x1, ...; P.row is the grid's row stride
    // (invocations per y for grid_1d, workgroups per y for per_workgroup).
    // The pipeline is cached by label, variant and binding layout: anything
    // else that changes the body must be part of `variant`.
    void run_shader(const char *label, const std::vector<Operand> &ops, const std::vector<int64_t> &args, const core::Grid &grid,
                    const std::string &body, const std::string &variant = "");

    // One workgroup per item: item = wid.x + wid.y * P.row.
    core::Grid per_workgroup(int64_t items);
}
