#pragma once
// Batched dense factorizations and triangular solves (float32).
//
// Recursive blocked algorithms: a shader factors (or inverts) one diagonal
// block or panel of kFactorBlock columns per matrix, everything else is GEMM.
// All matrices are [B, rows, cols] with arbitrary strides, modified in place.

#include <ATen/ATen.h>

namespace torch_webgpu::kernels
{
    constexpr int64_t kFactorBlock = 32;

    // Lower Cholesky factor of a (its lower triangle is read; the strict
    // upper triangle is left as is). info: int32 [B], LAPACK convention.
    void cholesky_inplace(const at::Tensor &a, const at::Tensor &info);

    // LU with (optional) partial pivoting. pivots: int32 [B, min(m, n)],
    // 1-based row interchanges; info: int32 [B]. m must not exceed max_lu_rows().
    int64_t max_lu_rows();
    void lu_inplace(const at::Tensor &a, const at::Tensor &pivots, const at::Tensor &info, bool pivot);

    // Applies LU row interchanges to the rows of x (any 4-byte dtype).
    void apply_pivots(const at::Tensor &x, const at::Tensor &pivots, bool reverse);

    // x <- t^-1 x for triangular t; only its triangle is read (and not the
    // diagonal if unit).
    void solve_triangular_inplace(const at::Tensor &t, const at::Tensor &x, bool lower, bool unit);
}
