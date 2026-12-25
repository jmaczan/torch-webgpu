#pragma once
// Batched dense factorizations and triangular solves for float32; Cholesky,
// LU and the solves also for complex64.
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
    int64_t max_lu_rows(bool complex);
    void lu_inplace(const at::Tensor &a, const at::Tensor &pivots, const at::Tensor &info, bool pivot);

    // Applies LU row interchanges to the rows of x (any 4-byte dtype).
    void apply_pivots(const at::Tensor &x, const at::Tensor &pivots, bool reverse);

    // x <- t^-1 x for triangular t; only its triangle is read (and not the
    // diagonal if unit).
    void solve_triangular_inplace(const at::Tensor &t, const at::Tensor &x, bool lower, bool unit);

    // Householder QR: R above the diagonal, reflectors below, tau [B, min(m, n)]
    // (LAPACK geqrf convention). m must not exceed max_qr_rows().
    int64_t max_qr_rows();
    void qr_inplace(const at::Tensor &a, const at::Tensor &tau);

    // c <- Q c (or Q^T c) for the tau.size(1) reflectors in a's columns.
    // c_is_identity: c holds an identity (Q c only), whose zeros are skipped.
    void apply_reflectors(const at::Tensor &a, const at::Tensor &tau, const at::Tensor &c, bool transpose, bool c_is_identity = false);

    // Batches of small matrices (jacobi.cpp). info: int32 [B], 1 for inputs
    // that are not finite.
    bool jacobi_fits(int64_t m, int64_t n, bool rotations); // in shared memory
    // Ascending eigenvalues w [B, n] and eigenvectors (unless undefined) of
    // symmetric matrices, of which the lower triangle is read.
    void jacobi_eigh(const at::Tensor &a, const at::Tensor &w, const at::Tensor &vectors, const at::Tensor &info);
    // a [B, m, n] = u diag(s) v^T, m >= n; u and v both or neither defined.
    void jacobi_svd(const at::Tensor &a, const at::Tensor &s, const at::Tensor &u, const at::Tensor &v, const at::Tensor &info);
}
