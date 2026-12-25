// scaled_dot_product_attention through PyTorch's "overrideable" SDPA backend:
// our _fused_sdp_choice picks the fused WGSL kernel (kernels/attention) when
// it applies (no dropout, head dims <= 128 (256 for long sequences), enough
// shared memory) and the math path otherwise. The backward recomputes the
// probabilities in chunks of query rows.

#include <ATen/ATen.h>

#include <numeric>
#include <ATen/SDPBackend.h>
#include <ATen/native/transformers/attention.h>
#include <torch/library.h>

#include <cmath>

#include "core/binding_set.h"
#include "kernels/attention.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;

    namespace
    {
        bool float_dtype(const Tensor &t)
        {
            return t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf || t.scalar_type() == at::kBFloat16;
        }

        int64_t sdp_choice(const Tensor &q, const Tensor &k, const Tensor &v, const std::optional<Tensor> &mask,
                           double dropout_p, bool, std::optional<double>, bool enable_gqa)
        {
            const auto math = static_cast<int64_t>(at::SDPBackend::math);
            if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || dropout_p > 0.0)
                return math;
            if (!float_dtype(q) || k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type())
                return math;
            // Symbolic while tracing dynamic shapes, where size() would pin the
            // lengths and recompile for every new one.
            const auto qs = q.sym_sizes(), ks = k.sym_sizes(), vs = v.sym_sizes();
            if (qs[0] != ks[0] || ks[0] != vs[0] || ks[2] != vs[2] || qs[3] != ks[3] || ks[1] != vs[1] || ks[1] == 0 ||
                qs[1] % ks[1] != 0 || (!enable_gqa && qs[1] != ks[1]))
                return math;
            // Decode shapes (a few queries): the decode kernel, one workgroup
            // per query row. Otherwise the flash kernel (blocks of 16+ rows).
            const int64_t d = qs[3].guard_int(__FILE__, __LINE__), dv = vs[3].guard_int(__FILE__, __LINE__);
            // (Unknown lengths take the fused call, which picks its kernel when
            // it runs: no guard splits the range of lengths.)
            const bool dynamic = qs[0].is_symbolic() || qs[1].is_symbolic() || qs[2].is_symbolic() || ks[2].is_symbolic();
            const bool decode = !qs[2].is_symbolic() && qs[2] <= kernels::kDecodeMaxQueries && ks[2] >= 1 &&
                                kernels::attention_decode_fits(1, d, dv);
            if (!decode && !kernels::attention_fits(d, dv))
                return math;
            // The flash kernel works on blocks of 16 or more query rows; for other
            // short query blocks the math path parallelizes better over keys,
            // unless its materialized scores would be large.
            if (!dynamic && !decode && qs[2] < 16 && qs[0] * qs[1] * qs[2] * ks[2] < int64_t(16) << 20)
                return math;
            if (!decode && std::max(d, dv) > kernels::kAttentionFastHeadDim && (dynamic || qs[0] * qs[1] * qs[2] * ks[2] < int64_t(64) << 20))
                return math;
            if (mask.has_value() && mask->defined())
            {
                if (mask->dim() > 4 || !(float_dtype(*mask) || mask->scalar_type() == at::kBool))
                    return math;
                try
                {
                    (void)mask->expand_symint({qs[0], qs[1], qs[2], ks[2]});
                }
                catch (const c10::Error &)
                {
                    return math;
                }
            }
            return static_cast<int64_t>(at::SDPBackend::overrideable);
        }

        // A tensor of `shape` with `like`'s dimension order (as PyTorch's meta
        // function alloc_with_matching_layout does), so compiled graphs see
        // the strides they were traced with.
        Tensor alloc_matching_layout(const Tensor &like, at::IntArrayRef shape)
        {
            if (like.sizes() == shape)
                return at::empty_like(like, at::MemoryFormat::Preserve);
            std::vector<int64_t> order(like.dim());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b)
                             {
                                 auto key = [&](int64_t d) { return like.stride(d) ? like.stride(d) : std::numeric_limits<int64_t>::max(); };
                                 return key(a) < key(b); });
            std::vector<int64_t> strides(like.dim());
            int64_t st = 1;
            for (int64_t d : order)
            {
                strides[d] = st;
                st *= shape[d];
            }
            return at::empty_strided(shape, strides, like.options());
        }

        double scale_of(const Tensor &q, std::optional<double> scale)
        {
            return scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(q.size(-1)));
        }

        // Boolean masks (True = visible) as additive ones.
        Tensor additive_bias(const Tensor &mask, const at::TensorOptions &opts)
        {
            if (!mask.defined() || mask.scalar_type() != at::kBool)
                return mask;
            return at::where(mask, at::zeros({}, opts), at::full({}, -std::numeric_limits<double>::infinity(), opts));
        }

        std::tuple<Tensor, Tensor, Tensor, Tensor, c10::SymInt, c10::SymInt, Tensor, Tensor, Tensor>
        sdpa_overrideable_fn(const Tensor &q, const Tensor &k, const Tensor &v, const std::optional<Tensor> &attn_bias,
                             double dropout_p, bool is_causal, bool, std::optional<double> scale)
        {
            TORCH_CHECK(dropout_p == 0.0, "torch_webgpu: fused attention does not support dropout");
            const int64_t B = q.size(0), H = q.size(1), Lq = q.size(2), Lk = k.size(2), Dv = v.size(3);
            Tensor out = alloc_matching_layout(q, {B, H, Lq, Dv});
            Tensor lse = at::empty({B, H, Lq}, q.options().dtype(at::kFloat));
            Tensor bias;
            if (attn_bias.has_value() && attn_bias->defined())
            {
                bias = additive_bias(*attn_bias, q.options());
                bias = bias.expand({B, H, Lq, Lk});
            }
            if (Lq <= kernels::kDecodeMaxQueries && kernels::attention_decode_fits(Lk, q.size(3), Dv))
                kernels::run_attention_decode(q, k, v, bias, is_causal, scale_of(q, scale), out, lse);
            else
                kernels::run_attention(q, k, v, bias, is_causal, scale_of(q, scale), out, lse);
            // Shapes as in the meta function: no cumulative lengths, scalar
            // (unused) philox seed / offset.
            Tensor seed = at::empty({}, q.options().dtype(at::kLong));
            Tensor offset = at::empty({}, q.options().dtype(at::kLong));
            return {out, lse, Tensor(), Tensor(), Lq, Lk, seed, offset, Tensor()};
        }

        // Scores per chunk of the backward (two float32 buffers of them), and
        // the chunk size below which skipping masked keys doesn't pay.
        constexpr int64_t kMaxScores = int64_t(1) << 26, kCausalChunk = int64_t(12) << 20;

        // Backward from recomputed probabilities: five matrix products around
        // one elementwise kernel.
        std::tuple<Tensor, Tensor, Tensor, Tensor> sdpa_overrideable_backward_fn(
            const Tensor &grad_out, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &attn_bias,
            std::array<bool, 4> mask, const Tensor &out, const Tensor &lse, const Tensor &, const Tensor &, c10::SymInt,
            c10::SymInt, double, bool is_causal, const Tensor &, const Tensor &, std::optional<double> scale)
        {
            const int64_t B = q.size(0), H = q.size(1), Lq = q.size(2), D = q.size(3);
            const int64_t Hk = k.size(1), Lk = k.size(2);
            const int64_t G = H / Hk;
            const double sc = scale_of(q, scale);
            if (out.numel() == 0 || Lk == 0)
                return {at::zeros_like(q), at::zeros_like(k), at::zeros_like(v), attn_bias.defined() ? at::zeros_like(attn_bias) : Tensor()};
            const auto acc = at::kFloat;
            const bool float_bias = attn_bias.defined() && attn_bias.scalar_type() != at::kBool;
            Tensor bias = additive_bias(attn_bias, q.options());
            if (bias.defined())
                bias = bias.expand({B, H, Lq, Lk});
            // [B, Hk, G * L, D] float32: the query heads sharing a kv head act
            // as more queries, so the products sum their gradients.
            auto rows = [&](const Tensor &t)
            { return t.to(acc).reshape({B, Hk, t.size(1) / Hk, t.size(2), t.size(3)}).contiguous(); };
            Tensor qf = rows(q), go = rows(grad_out), kf = rows(k).squeeze(2), vf = rows(v).squeeze(2);
            Tensor dot = (go * rows(out)).sum(-1).view({B, H, Lq});

            // In chunks of query rows: bounds the memory of the scores, and
            // causal chunks skip the keys after their last row.
            const int64_t total = B * H * Lq * Lk;
            const int64_t max_scores = std::min<int64_t>(kMaxScores, core::max_binding_size() / 4);
            int64_t step = std::max<int64_t>(max_scores / (B * H * Lk), 1);
            if (is_causal)
                if (const int64_t chunks = std::min<int64_t>({4, total / kCausalChunk, Lq / 64}); chunks > 1)
                    step = std::min(step, (Lq + chunks - 1) / chunks);
            Tensor gq, gk, gv, gb;
            if (mask[0])
                gq = at::empty({B, H, Lq, D}, q.options().dtype(acc));
            if (mask[3] && float_bias)
                gb = at::zeros(attn_bias.sizes(), q.options().dtype(acc));
            // (the score gradients come with the scale applied, except for the bias)
            auto scaled = [&](Tensor t) { return gb.defined() ? t.mul_(sc) : t; };
            for (int64_t q0 = 0; q0 < Lq; q0 += step)
            {
                const int64_t n = std::min(step, Lq - q0), nk = is_causal ? std::min(Lk, q0 + n) : Lk;
                auto part = [&](const Tensor &t) { return t.narrow(3, q0, n).reshape({B, Hk, G * n, t.size(4)}); };
                Tensor kn = kf.narrow(2, 0, nk), vn = vf.narrow(2, 0, nk), qn = part(qf), gn = part(go);
                Tensor bn = bias.defined() ? bias.narrow(2, q0, n).narrow(3, 0, nk) : Tensor();
                const std::vector<int64_t> shape{B, H, n, nk};
                Tensor p = at::matmul(qn, kn.transpose(-2, -1)), ds = at::matmul(gn, vn.transpose(-2, -1));
                // The rows' maxima and sums; log-sum-exp holds both, except
                // when a finite mask value (finfo.min) covers a whole row.
                Tensor stats = at::empty({3, B, H, n}, q.options().dtype(acc));
                if (float_bias)
                {
                    Tensor s = at::add(bn, p.view(shape), sc).to(acc);
                    if (is_causal)
                        s.masked_fill_(at::ones({n, nk}, q.options().dtype(at::kBool)).triu(q0 + 1), -std::numeric_limits<double>::infinity());
                    Tensor m = s.amax(-1, true);
                    stats[0].copy_(m.squeeze(-1));
                    stats[1].copy_(s.sub_(m).exp_().sum(-1));
                }
                else
                {
                    stats[0].copy_(lse.narrow(2, q0, n));
                    stats[1].fill_(1.0);
                }
                stats[2].copy_(dot.narrow(2, q0, n));
                kernels::run_attention_score_grads(p.view(shape), ds.view(shape), bn, stats, is_causal, q0, sc, gb.defined() ? 1.0 : sc);
                auto accumulate = [&](Tensor &sum, const Tensor &like, Tensor part)
                {
                    if (!sum.defined() && nk == Lk)
                        sum = part;
                    else
                    {
                        if (!sum.defined())
                            sum = at::zeros_like(like);
                        sum.narrow(2, 0, nk).add_(part);
                    }
                };
                if (mask[0])
                    gq.narrow(2, q0, n).copy_(scaled(at::matmul(ds, kn)).view({B, H, n, D}));
                if (mask[1])
                    accumulate(gk, kf, scaled(at::matmul(ds.transpose(-2, -1), qn)));
                if (mask[2])
                    accumulate(gv, vf, at::matmul(p.transpose(-2, -1), gn));
                if (gb.defined())
                {
                    Tensor target = gb;
                    while (target.dim() < 4)
                        target = target.unsqueeze(0);
                    if (target.size(2) != 1)
                        target = target.narrow(2, q0, n);
                    if (target.size(3) != 1)
                        target = target.narrow(3, 0, nk);
                    target.add_(ds.view(shape).sum_to_size(target.sizes()));
                }
            }
            auto finish = [](const Tensor &t, const Tensor &like) { return t.defined() ? t.to(like.scalar_type()) : t; };
            gq = finish(gq, q), gk = finish(gk, k), gv = finish(gv, v), gb = finish(gb, attn_bias);
            // Gradients take their input's layout (empty_like in the meta).
            auto like = [](const Tensor &g, const Tensor &t)
            {
                if (!g.defined() || g.strides() == t.strides())
                    return g;
                return at::empty_like(t, at::MemoryFormat::Preserve).copy_(g);
            };
            return {like(gq, q), like(gk, k), like(gv, v), attn_bias.defined() ? like(gb, attn_bias) : gb};
        }

        // ------------------------------------------------------------------
        // nn.MultiheadAttention / nn.TransformerEncoderLayer inference fast
        // paths (eval mode), composed from linear, layer_norm and the fused
        // SDPA kernels. Masks follow MultiheadAttention.merge_masks: type 0
        // [L, S], 1 key padding [B, S], 2 [B, H, L, S]; bool True = masked,
        // float masks are additive.
        Tensor additive_mask(const std::optional<Tensor> &mask, std::optional<int64_t> mask_type, int64_t B,
                             int64_t S, const at::TensorOptions &opts)
        {
            if (!mask.has_value() || !mask->defined())
                return Tensor();
            Tensor m = *mask;
            if (mask_type.has_value() && *mask_type == 1)
                m = m.view({B, 1, 1, S});
            if (m.scalar_type() == at::kBool)
                return at::where(m, at::full({}, -std::numeric_limits<double>::infinity(), opts), at::zeros({}, opts));
            return m.to(opts.dtype());
        }

        // x [B, L, E] -> attention output before the output projection's
        // bias is added ([B, L, E]); weights [B, H, L, S] if requested.
        std::tuple<Tensor, Tensor> mha_core(const Tensor &q_in, const Tensor &k_in, const Tensor &v_in, int64_t E,
                                            int64_t H, const Tensor &qkv_w, const Tensor &qkv_b, const Tensor &proj_w,
                                            const Tensor &proj_b, const std::optional<Tensor> &mask,
                                            std::optional<int64_t> mask_type, bool need_weights)
        {
            const int64_t B = q_in.size(0), L = q_in.size(1), S = k_in.size(1), Dh = E / H;
            Tensor q, k, v;
            if (q_in.is_same(k_in) && k_in.is_same(v_in))
            {
                auto qkv = at::linear(q_in, qkv_w, qkv_b).chunk(3, -1);
                q = qkv[0], k = qkv[1], v = qkv[2];
            }
            else
            {
                auto w = qkv_w.chunk(3, 0);
                auto b = qkv_b.chunk(3, 0);
                q = at::linear(q_in, w[0], b[0]);
                k = at::linear(k_in, w[1], b[1]);
                v = at::linear(v_in, w[2], b[2]);
            }
            q = q.view({B, L, H, Dh}).transpose(1, 2);
            k = k.view({B, S, H, Dh}).transpose(1, 2);
            v = v.view({B, S, H, Dh}).transpose(1, 2);
            Tensor am = additive_mask(mask, mask_type, B, S, q.options());
            Tensor weights;
            Tensor o;
            if (need_weights)
            {
                Tensor sc = at::matmul(q, k.transpose(-2, -1)).mul_(1.0 / std::sqrt(static_cast<double>(Dh)));
                if (am.defined())
                    sc = sc + am;
                weights = at::_safe_softmax(sc, -1);
                o = at::matmul(weights, v);
            }
            else
            {
                o = at::scaled_dot_product_attention(q, k, v, am.defined() ? std::optional<Tensor>(am) : std::nullopt);
            }
            o = o.transpose(1, 2).reshape({B, L, E});
            return {at::linear(o, proj_w, proj_b), weights};
        }

        std::tuple<Tensor, Tensor> native_mha_fn(const Tensor &query, const Tensor &key, const Tensor &value,
                                                 int64_t embed_dim, int64_t num_head, const Tensor &qkv_weight,
                                                 const Tensor &qkv_bias, const Tensor &proj_weight,
                                                 const Tensor &proj_bias, const std::optional<Tensor> &mask,
                                                 bool need_weights, bool average_attn_weights,
                                                 std::optional<int64_t> mask_type)
        {
            TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3,
                        "torch_webgpu: _native_multi_head_attention expects batched 3-D inputs");
            auto [out, w] = mha_core(query, key, value, embed_dim, num_head, qkv_weight, qkv_bias, proj_weight,
                                     proj_bias, mask, mask_type, need_weights);
            if (need_weights && average_attn_weights)
                w = w.mean(1);
            return {out, need_weights ? w : at::empty({0}, query.options())};
        }

        Tensor transformer_encoder_layer_fn(const Tensor &src, int64_t embed_dim, int64_t num_heads,
                                            const Tensor &qkv_weight, const Tensor &qkv_bias,
                                            const Tensor &proj_weight, const Tensor &proj_bias, bool use_gelu,
                                            bool norm_first, double eps, const Tensor &norm_weight_1,
                                            const Tensor &norm_bias_1, const Tensor &norm_weight_2,
                                            const Tensor &norm_bias_2, const Tensor &ffn_weight_1,
                                            const Tensor &ffn_bias_1, const Tensor &ffn_weight_2,
                                            const Tensor &ffn_bias_2, const std::optional<Tensor> &mask,
                                            std::optional<int64_t> mask_type)
        {
            TORCH_CHECK(src.dim() == 3, "torch_webgpu: _transformer_encoder_layer_fwd expects [B, L, E] input");
            auto sa = [&](const Tensor &h)
            {
                return std::get<0>(mha_core(h, h, h, embed_dim, num_heads, qkv_weight, qkv_bias, proj_weight,
                                            proj_bias, mask, mask_type, false));
            };
            auto ff = [&](const Tensor &h)
            {
                Tensor t = at::linear(h, ffn_weight_1, ffn_bias_1);
                t = use_gelu ? at::gelu(t) : at::relu(t);
                return at::linear(t, ffn_weight_2, ffn_bias_2);
            };
            const std::vector<int64_t> shape{embed_dim};
            Tensor x = src;
            if (norm_first)
            {
                x = x + sa(at::layer_norm(x, shape, norm_weight_1, norm_bias_1, eps));
                x = x + ff(at::layer_norm(x, shape, norm_weight_2, norm_bias_2, eps));
            }
            else
            {
                x = at::layer_norm(x + sa(x), shape, norm_weight_1, norm_bias_1, eps);
                x = at::layer_norm(x + ff(x), shape, norm_weight_2, norm_bias_2, eps);
            }
            return x;
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_native_multi_head_attention", TORCH_FN(native_mha_fn));
        m.impl("_transformer_encoder_layer_fwd", TORCH_FN(transformer_encoder_layer_fn));
        m.impl("_scaled_dot_product_fused_attention_overrideable", TORCH_FN(sdpa_overrideable_fn));
        m.impl("_scaled_dot_product_fused_attention_overrideable_backward", TORCH_FN(sdpa_overrideable_backward_fn));
    }
}

namespace at::native
{
    REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &torch_webgpu::ops::sdp_choice);
}
