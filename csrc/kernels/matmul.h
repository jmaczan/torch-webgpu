#pragma once
// Batched GEMM:  out[b] = beta * bias[b] + alpha * (a[b] @ w[b])
//
// a: [B, M, K], w: [B, K, N], out: [B, M, N], bias broadcastable to out
// (stride-0 dims allowed). All operands may have arbitrary strides
// (transposed views need no copy). Accumulation is in f32 for floating
// dtypes and i32 for integral ones.

#include <ATen/ATen.h>

#include <string>
#include <c10/core/Scalar.h>

namespace torch_webgpu::kernels
{
    // The tiled GEMM's inner loops, shared by matmul and custom_gemm. A
    // 16 x 16 workgroup computes a bm x bn output tile (multiples of 64), bk
    // values of k at a time; thread (tx, ty) owns rows m0 + ty * bm / 16 + i
    // and columns n0 + tx * bn / 16 + j. Its operands for one k are whole
    // vec4s in shared memory: a quarter of the loads of a scalar layout, and
    // shared-memory loads bound the kernel.
    struct GemmTile
    {
        int bm, bn, bk;
    };
    // Module-scope declarations (shared memory) for element type T.
    std::string gemm_tile_decls(const GemmTile &t, const char *T);
    // Statements accumulating the tile over k in [kbeg, kend) into
    // `acc[i][j]`; expects tx, ty, tid, m0, n0, kbeg, kend, P.M and P.N.
    // `la` / `lw` are the starts of calls completed with "m, k)" / "k, n)".
    std::string gemm_tile_loop(const GemmTile &t, const char *T, const std::string &la, const std::string &lw,
                               bool a_k_fast, bool w_n_fast);

    // 3-D operands. `bias` may be undefined (then beta is ignored).
    void run_matmul(const at::Tensor &a, const at::Tensor &w, const at::Tensor &out, const at::Tensor &bias,
                    const c10::Scalar &beta, const c10::Scalar &alpha);

    // Several linear layers on one input in a single dispatch (horizontal
    // fusion of decode GEMVs, e.g. q/k/v projections):
    //   out[:, N_0 + ... + N_{j-1} : ... + N_j] = x @ weights[j].T + biases[j]
    // x: [M, K] float32, weights[j]: [N_j, K] float32 contiguous, biases[j]
    // undefined or [N_j], out: [M, sum N_j] contiguous. Returns false (and
    // does nothing) when the shapes, layouts or device limits don't allow it.
    bool run_multi_gemv(const at::Tensor &x, const std::vector<at::Tensor> &weights,
                        const std::vector<at::Tensor> &biases, const at::Tensor &out);

    // multi_gemv whose input x is computed per workgroup (decode fusion):
    //   kind 1 (RMSNorm): h = a (+ b, stored into h), x = w * (h / rms(h))
    //   kind 2 (SwiGLU):  x = silu(a) * b
    // Intermediate results are rounded to the tensors' dtype, as the
    // unfused graph stores them. a, b, h: [M, K]; norm_weight: [K].
    struct GemvPrologue
    {
        int kind = 0;
        at::Tensor a, b, norm_weight, h;
        double eps = 0.0;
    };
    bool run_multi_gemv_prologue(const GemvPrologue &pro, const std::vector<at::Tensor> &weights,
                                 const std::vector<at::Tensor> &biases, const at::Tensor &out);
}
