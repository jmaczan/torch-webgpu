#pragma once
// Fused (flash) scaled-dot-product attention forward.

#include <ATen/ATen.h>

#include <optional>

namespace torch_webgpu::kernels
{
    // Largest head dimension the fused kernel handles, and the largest at
    // which it beats matrix products through materialized scores (beyond, it
    // only saves memory).
    constexpr int64_t kAttentionMaxHeadDim = 256, kAttentionFastHeadDim = 128;

    // Whether the device's shared memory fits the kernel for head dims d, dv.
    bool attention_fits(int64_t d, int64_t dv);

    // q [B, Hq, Lq, D], k [B, Hk, Lk, D], v [B, Hk, Lk, Dv] (any strides;
    // Hq % Hk == 0, query head h reads kv head h / (Hq / Hk)); bias
    // broadcastable to [B, Hq, Lq, Lk] (additive) or undefined.
    // out [B, Hq, Lq, Dv], lse [B, Hq, Lq] (float32): log-sum-exp of the
    // scaled, masked scores (-inf for fully masked rows, whose output is 0).
    // Causal masking is top-left aligned (key j visible to query i iff j <= i).
    void run_attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &bias,
                       bool causal, double scale, const at::Tensor &out, const at::Tensor &lse);

    // The elementwise part of the backward, in place: the products
    // s = q k^T (unscaled) and gv = g v^T, [B, Hq, Lq, Lk] contiguous float32,
    // become the probabilities P = e^(score - m) / l and the scores' gradient
    // grad_scale * P * (gv - g . out). stats: [3, B, Hq, Lq] (contiguous,
    // float32) with each row's m (maximum, or log-sum-exp with l = 1), l and
    // g . out. Row i is query q0 + i for the causal mask.
    void run_attention_score_grads(const at::Tensor &s, const at::Tensor &gv, const at::Tensor &bias,
                                   const at::Tensor &stats, bool causal, int64_t q0, double scale, double grad_scale);

    // Decode-shaped attention (few queries against a long key sequence):
    // one workgroup per query row, scores held in shared memory. Same
    // operands and semantics as run_attention.
    constexpr int64_t kDecodeMaxQueries = 4;
    bool attention_decode_fits(int64_t lk, int64_t d, int64_t dv);
    void run_attention_decode(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &bias,
                              bool causal, double scale, const at::Tensor &out, const at::Tensor &lse);
}
