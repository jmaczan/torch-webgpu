// Random sampling: uniform_, normal_, bernoulli_, random_, exponential_,
// geometric_, log_normal_, cauchy_, normal(mean, std), gamma, Dirichlet,
// Poisson, multinomial, randperm, rrelu, native_dropout.
//
// Values come from a counter-based Philox4x32-10 generator evaluated in the
// kernel (like CUDA): key = generator seed, counter = (element/4, kernel
// offset). Each launch advances the generator offset, so results are
// reproducible with torch.manual_seed and independent between calls.

#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <torch/library.h>

#include <cmath>
#include <functional>
#include <limits>

#include "core/binding_set.h"
#include "core/generator.h"
#include "core/kernel.h"
#include "core/stream.h"
#include <ATen/native/Resize.h>
#include "kernels/elementwise.h"
#include "kernels/math.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Scalar;
    using at::Tensor;
    using kernels::CT;
    using kernels::ElementwiseOp;

    namespace
    {
        const std::string &philox_wgsl()
        {
            static const std::string s = R"(
// mulhilo comes from the WGSL prelude.
fn philox(ctr0: vec4<u32>, key0: vec2<u32>) -> vec4<u32> {
    var c = ctr0;
    var k = key0;
    for (var r = 0u; r < 10u; r++) {
        let p0 = mulhilo(0xD2511F53u, c.x);
        let p1 = mulhilo(0xCD9E8D57u, c.z);
        c = vec4<u32>(p1.x ^ c.y ^ k.x, p1.y, p0.x ^ c.w ^ k.y, p0.y);
        k = k + vec2<u32>(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}
// Random words for linear index idx: lanes of one Philox call per 4 elements.
fn rng4(idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> vec4<u32> {
    return philox(vec4<u32>(idx >> 2u, 0u, off_lo, off_hi), vec2<u32>(seed_lo, seed_hi));
}
fn rng_u32(idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> u32 {
    return rng4(idx, seed_lo, seed_hi, off_lo, off_hi)[idx & 3u];
}
// 64 random bits for linear index idx (separate stream from rng_u32).
fn rng_u64(idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> vec2<u32> {
    let r = philox(vec4<u32>(idx >> 1u, 1u, off_lo, off_hi), vec2<u32>(seed_lo, seed_hi));
    return select(r.xy, r.zw, (idx & 1u) == 1u);
}
// Uniform in [0, 1) with 24 bits of randomness.
fn u01(w: u32) -> f32 { return f32(w >> 8u) * 5.9604644775390625e-8; }
// Uniform in (0, 1].
fn u01_open0(w: u32) -> f32 { return (f32(w >> 8u) + 1.0) * 5.9604644775390625e-8; }
fn randn(idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> f32 {
    let r = rng4(idx, seed_lo, seed_hi, off_lo, off_hi);
    let lane = idx & 3u;
    var a = r.x; var b = r.y;
    if (lane >= 2u) { a = r.z; b = r.w; }
    let rad = sqrt(-2.0 * log(u01_open0(a)));
    let th = 6.283185307179586 * u01(b);
    return select(rad * cos_f(th), rad * sin_f(th), (lane & 1u) == 1u);
}
)";
            return s;
        }

        // Runs `code` (which may call RNG(...) helpers via the s0..s3 seed/offset
        // scalars) over self in place, then advances the generator.
        void rng_fill(Tensor &self, const std::optional<at::Generator> &gen, const char *name, const std::string &code_f,
                      const std::string &code_i, std::vector<std::pair<Scalar, CT>> extra_scalars, CT out_ct,
                      const Tensor &input = Tensor(), const std::string *helpers = nullptr, const Tensor &input2 = Tensor())
        {
            if (self.numel() == 0)
                return;
            auto *g = core::get_generator(gen);
            uint64_t seed, offset;
            {
                std::lock_guard<std::mutex> lock(g->mutex_);
                std::tie(seed, offset) = g->philox_engine_inputs(4);
            }
            // Contiguous scratch so the linear index is the element index.
            Tensor out = self.is_contiguous() ? self : at::empty(self.sizes(), self.options());
            at::TensorIteratorConfig cfg;
            cfg.add_output(out).resize_outputs(false).check_all_same_dtype(false).set_check_mem_overlap(false);
            if (input.defined())
                cfg.add_const_input(input);
            if (input2.defined())
                cfg.add_const_input(input2);
            auto iter = cfg.build();
            ElementwiseOp op;
            op.name = name;
            op.pass_index = true;
            op.in_ct = CT::F32;
            op.out_ct = out_ct;
            op.code = out_ct == CT::F32 ? code_f : code_i;
            op.math = true;
            op.static_helpers = helpers ? helpers : &philox_wgsl();
            auto word = [](uint64_t v, int hi)
            { return Scalar(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(hi ? v >> 32 : v)))); };
            op.scalars = {{word(seed, 0), CT::I32}, {word(seed, 1), CT::I32}, {word(offset, 0), CT::I32}, {word(offset, 1), CT::I32}};
            for (auto &s : extra_scalars)
                op.scalars.push_back(s);
            TORCH_CHECK(iter.can_use_32bit_indexing(), "torch_webgpu: random fill of > 2^32 elements is not supported");
            kernels::run_elementwise(iter, op);
            if (!out.is_same(self))
                self.copy_(out);
        }

#define RNG_ARGS "idx, bitcast<u32>(s0), bitcast<u32>(s1), bitcast<u32>(s2), bitcast<u32>(s3)"

        bool rng_dtype_ok(const Tensor &t) { return wgsl::is_compute_dtype(t.scalar_type()); }

        Tensor &uniform_fn(Tensor &self, double from, double to, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || !self.is_floating_point())
                return WEBGPU_FALLBACK0(uniform_)(self, from, to, gen);
            TORCH_CHECK(from <= to, "uniform_ expects to return a [from, to) range, but found from=", from, " > to=", to);
            rng_fill(self, gen, "uniform", "s4 + (s5 - s4) * u01(rng_u32(" RNG_ARGS "))", "", {{from, CT::F32}, {to, CT::F32}},
                     CT::F32);
            return self;
        }

        Tensor &normal_fn(Tensor &self, double mean, double std, std::optional<at::Generator> gen)
        {
            if (self.scalar_type() == at::kComplexFloat && mean == 0.0)
            {
                // Real and imaginary parts share the variance.
                Tensor r = at::view_as_real(self);
                normal_fn(r, 0.0, std / std::sqrt(2.0), gen);
                return self;
            }
            if (!rng_dtype_ok(self) || !self.is_floating_point())
                return WEBGPU_FALLBACK0(normal_)(self, mean, std, gen);
            TORCH_CHECK(std >= 0.0, "normal expects std >= 0.0, but found std ", std);
            rng_fill(self, gen, "normal", "s4 + s5 * randn(" RNG_ARGS ")", "", {{mean, CT::F32}, {std, CT::F32}}, CT::F32);
            return self;
        }

        Tensor &log_normal_fn(Tensor &self, double mean, double std, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || !self.is_floating_point())
                return WEBGPU_FALLBACK0(log_normal_)(self, mean, std, gen);
            TORCH_CHECK(std > 0.0, "log_normal_ expects std > 0.0, but found std=", std);
            rng_fill(self, gen, "log_normal", "exp(s4 + s5 * randn(" RNG_ARGS "))", "", {{mean, CT::F32}, {std, CT::F32}},
                     CT::F32);
            return self;
        }

        Tensor &exponential_fn(Tensor &self, double lambd, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || !self.is_floating_point())
                return WEBGPU_FALLBACK0(exponential_)(self, lambd, gen);
            TORCH_CHECK(lambd > 0.0, "exponential_ expects lambda > 0.0, but found lambda=", lambd);
            rng_fill(self, gen, "exponential", "-log(u01_open0(rng_u32(" RNG_ARGS "))) / s4", "", {{lambd, CT::F32}}, CT::F32);
            return self;
        }

        Tensor &geometric_fn(Tensor &self, double p, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || self.scalar_type() == at::kBool)
                return WEBGPU_FALLBACK0(geometric_)(self, p, gen);
            TORCH_CHECK(0 < p && p < 1, "geometric_ expects p to be in (0, 1), but got p=", p);
            const char *e = "ceil(log(u01_open0(rng_u32(" RNG_ARGS "))) / log(1.0 - s4))";
            rng_fill(self, gen, "geometric", e, std::string("i32(") + e + ")", {{p, CT::F32}},
                     self.is_floating_point() ? CT::F32 : CT::I32);
            return self;
        }

        Tensor &cauchy_fn(Tensor &self, double median, double sigma, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || !self.is_floating_point())
                return WEBGPU_FALLBACK0(cauchy_)(self, median, sigma, gen);
            rng_fill(self, gen, "cauchy", "s4 + s5 * tan_f(3.141592653589793 * (u01(rng_u32(" RNG_ARGS ")) - 0.5))", "",
                     {{median, CT::F32}, {sigma, CT::F32}}, CT::F32);
            return self;
        }

        Tensor &bernoulli_float_fn(Tensor &self, double p, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self))
                return WEBGPU_FALLBACK(bernoulli_, float)(self, p, gen);
            TORCH_CHECK(0 <= p && p <= 1, "bernoulli_ expects p to be in [0, 1], but got p=", p);
            CT ct = self.is_floating_point() ? CT::F32 : CT::I32;
            rng_fill(self, gen, "bernoulli", "select(0.0, 1.0, u01(rng_u32(" RNG_ARGS ")) < s4)",
                     "select(0, 1, u01(rng_u32(" RNG_ARGS ")) < s4)", {{p, CT::F32}}, ct);
            return self;
        }

        Tensor &bernoulli_tensor_fn(Tensor &self, const Tensor &p, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self) || !gpu_dtypes_ok({p}))
                return WEBGPU_FALLBACK(bernoulli_, Tensor)(self, p, gen);
            Tensor prob = p.to(self.device(), at::kFloat).expand(self.sizes()).contiguous();
            CT ct = self.is_floating_point() ? CT::F32 : CT::I32;
            rng_fill(self, gen, "bernoulli_t", "select(0.0, 1.0, u01(rng_u32(" RNG_ARGS ")) < x0)",
                     "select(0, 1, u01(rng_u32(" RNG_ARGS ")) < x0)", {}, ct, prob);
            return self;
        }

        Tensor bernoulli_fn(const Tensor &self, std::optional<at::Generator> gen)
        {
            Tensor out = at::empty_like(self);
            return bernoulli_tensor_fn(out, self, gen);
        }

        // random_(from, to): integers in [from, to). Range must fit in 32 bits.
        Tensor &random_from_fn(Tensor &self, int64_t from, std::optional<int64_t> to, std::optional<at::Generator> gen)
        {
            if (!rng_dtype_ok(self))
                return WEBGPU_FALLBACK(random_, from)(self, from, to, gen);
            // Default upper bound: the dtype's range (floats: 2^mantissa+1), capped at
            // 2^31 - 1 because integer compute is 32-bit.
            int64_t hi = 0;
            if (to.has_value())
                hi = *to;
            else
            {
                switch (self.scalar_type())
                {
                case at::kFloat: hi = int64_t(1) << 24; break;
                case at::kHalf: hi = int64_t(1) << 11; break;
                case at::kBFloat16: hi = int64_t(1) << 8; break;
                case at::kBool: hi = 2; break;
                case at::kByte: hi = 256; break;
                case at::kChar: hi = 128; break;
                case at::kShort: hi = 32768; break;
                default: hi = std::numeric_limits<int32_t>::max(); break;
                }
            }
            if (self.scalar_type() == at::kLong && !to.has_value())
                hi = std::numeric_limits<int64_t>::max();
            TORCH_CHECK(from < hi, "random_ expects 'from' to be less than 'to', but got from=", from, " >= to=", hi);
            if (self.scalar_type() == at::kLong &&
                (static_cast<uint64_t>(hi) - static_cast<uint64_t>(from) > (uint64_t(1) << 32) ||
                 from < std::numeric_limits<int32_t>::min() || from > std::numeric_limits<int32_t>::max()))
            {
                // 64-bit range: from + (64 random bits mod range), unsigned.
                const uint64_t range = static_cast<uint64_t>(hi) - static_cast<uint64_t>(from);
                rng_fill(self, gen, "random64", "",
                         "let r = rng_u64(" RNG_ARGS ");\n"
                         "    let m = u64_divmod(r, s5);\n"
                         "    return i64_add(s4, vec2<u32>(m.z, m.w));",
                         {{Scalar(from), CT::I64}, {Scalar(static_cast<int64_t>(range)), CT::I64}}, CT::I64);
                return self;
            }
            const int64_t range = hi - from;
            TORCH_CHECK(range <= (int64_t(1) << 32) && from >= std::numeric_limits<int32_t>::min() &&
                            from <= std::numeric_limits<int32_t>::max(),
                        "torch_webgpu: random_ ranges beyond 32 bits are not supported");
            CT ct = self.is_floating_point() ? CT::F32 : CT::I32;
            // s4 = from, s5 = range (as u32 bits; range == 2^32 encodes as 0)
            rng_fill(self, gen, "random",
                     "f32(s4) + f32(select(rng_u32(" RNG_ARGS ") % bitcast<u32>(s5), rng_u32(" RNG_ARGS "), bitcast<u32>(s5) == 0u))",
                     "s4 + bitcast<i32>(select(rng_u32(" RNG_ARGS ") % bitcast<u32>(s5), rng_u32(" RNG_ARGS "), bitcast<u32>(s5) == 0u))",
                     {{Scalar(from), CT::I32}, {Scalar(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(range)))), CT::I32}}, ct);
            return self;
        }
        Tensor &random_to_fn(Tensor &self, int64_t to, std::optional<at::Generator> gen)
        {
            return random_from_fn(self, 0, to, gen);
        }
        Tensor &random_fn(Tensor &self, std::optional<at::Generator> gen)
        {
            return random_from_fn(self, 0, std::nullopt, gen);
        }

        // native_dropout(input, p, train) -> (output, mask)
        std::tuple<Tensor, Tensor> native_dropout_fn(const Tensor &input, double p, std::optional<bool> train)
        {
            if (!gpu_dtypes_ok({input}))
                return WEBGPU_FALLBACK0(native_dropout)(input, p, train);
            if (input.numel() == 0 || !train.value_or(true) || p == 0)
                return {input.clone(), at::ones_like(input, input.options().dtype(at::kBool))};
            if (p == 1)
                return {at::zeros_like(input), at::zeros_like(input, input.options().dtype(at::kBool))};
            Tensor mask = at::empty_like(input, input.options().dtype(at::kBool), c10::MemoryFormat::Contiguous);
            bernoulli_float_fn(mask, 1.0 - p, std::nullopt);
            Tensor out = input * mask * (1.0 / (1.0 - p));
            return {out, mask};
        }

        Tensor native_dropout_backward_fn(const Tensor &grad, const Tensor &mask, double scale)
        {
            return grad * mask * scale;
        }

        // ------------------------------------------ gamma, Poisson
        // Rejection samplers: attempt k of element idx draws from its own
        // Philox block (idx, 16 + k).
        const std::string &rejection_wgsl()
        {
            static const std::string s = philox_wgsl() + R"(
struct Rng { idx: u32, k: u32, seed: vec2<u32>, off: vec2<u32>, };
fn rng_next(r: ptr<function, Rng>) -> vec4<u32> {
    let w = philox(vec4<u32>((*r).idx, 16u + (*r).k, (*r).off), (*r).seed);
    (*r).k += 1u;
    return w;
}
// Marsaglia and Tsang
fn std_gamma(a0: f32, idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> f32 {
    if (!(a0 > 0.0)) { return select(nan_f(), 0.0, a0 == 0.0); }
    var r = Rng(idx, 0u, vec2<u32>(seed_lo, seed_hi), vec2<u32>(off_lo, off_hi));
    var a = a0;
    var log_scale = 0.0;
    if (a < 1.0) {
        log_scale = log(u01_open0(rng_next(&r).x)) / a;
        a += 1.0;
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / sqrt(9.0 * d);
    var v = 1.0;
    for (var i = 0u; i < 64u; i++) {
        let w = rng_next(&r);
        let x = sqrt(-2.0 * log(u01_open0(w.x))) * cos(6.283185307179586 * u01(w.y));
        let y = 1.0 + c * x;
        if (y <= 0.0) { continue; }
        v = y * y * y;
        let u = u01_open0(w.z);
        let xx = x * x;
        if (u < 1.0 - 0.0331 * xx * xx || log(u) < 0.5 * xx + d * (1.0 - v + log(v))) { break; }
    }
    return max(d * v * exp(log_scale), 1.17549435e-38);
}
// log of the Poisson probability of k (Stirling, without cancellation)
fn poisson_logp(k: f32, lam: f32) -> f32 {
    if (k < 1.0) { return -lam; }
    let e = (k - lam) / lam;
    var h = (1.0 + e) * log(1.0 + e) - e;
    if (abs(e) < 0.1) { h = e * e * (0.5 + e * (-1.0 / 6.0 + e * (1.0 / 12.0 + e * (-0.05 + e / 30.0)))); }
    return -lam * h - 0.5 * log(6.283185307179586 * k) - 1.0 / (12.0 * k);
}
fn poisson(lam: f32, idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> f32 {
    if (!(lam > 0.0)) { return select(nan_f(), 0.0, lam == 0.0); }
    var r = Rng(idx, 0u, vec2<u32>(seed_lo, seed_hi), vec2<u32>(off_lo, off_hi));
    if (lam < 10.0) {
        // Counts arrivals (Knuth).
        let stop = exp(-lam);
        var p = 1.0;
        var k = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let w = rng_next(&r);
            for (var j = 0u; j < 4u; j++) {
                p *= u01_open0(w[j]);
                if (p <= stop) { return k; }
                k += 1.0;
            }
        }
        return k;
    }
    // Hormann's transformed rejection (PTRS)
    let b = 0.931 + 2.53 * sqrt(lam);
    let a = -0.059 + 0.02483 * b;
    let ia = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    for (var i = 0u; i < 64u; i++) {
        let w = rng_next(&r);
        let u = u01(w.x) - 0.5;
        let v = u01_open0(w.y);
        let us = 0.5 - abs(u);
        let k = floor((2.0 * a / max(us, 1e-9) + b) * u + lam + 0.43);
        if (us >= 0.07 && v <= vr) { return k; }
        if (k < 0.0 || (us < 0.013 && v > us)) { continue; }
        if (log(v * ia / (a / (us * us) + b)) <= poisson_logp(k, lam)) { return k; }
    }
    return floor(lam);
}
// x log(x / m) + m - x, without cancellation near x = m
fn deviance(x: f32, m: f32) -> f32 {
    if (x <= 0.0) { return m; }
    let e = (x - m) / m;
    if (abs(e) < 0.1) { return m * e * e * (0.5 + e * (-1.0 / 6.0 + e * (1.0 / 12.0 + e * (-0.05 + e / 30.0)))); }
    return m * ((1.0 + e) * log(1.0 + e) - e);
}
// log(k!) minus Stirling's formula
fn stirling_tail(k: f32) -> f32 {
    if (k < 1.0) { return 0.0; }
    let r = 1.0 / k;
    return r * (1.0 / 12.0 - r * r * (1.0 / 360.0 - r * r / 1260.0));
}
// log of the binomial probability of k, 0 < k < n (Loader)
fn binomial_logp(k: f32, n: f32, p: f32) -> f32 {
    return stirling_tail(n) - stirling_tail(k) - stirling_tail(n - k) - deviance(k, n * p) - deviance(n - k, n * (1.0 - p)) +
           0.5 * log(n / (6.283185307179586 * k * (n - k)));
}
fn binomial(count: f32, prob: f32, idx: u32, seed_lo: u32, seed_hi: u32, off_lo: u32, off_hi: u32) -> f32 {
    if (isnan_f(count) || isnan_f(prob)) { return nan_f(); }
    if (count <= 0.0 || prob <= 0.0) { return 0.0; }
    if (prob >= 1.0) { return count; }
    let flip = prob > 0.5;
    let p = select(prob, 1.0 - prob, flip);
    var r = Rng(idx, 0u, vec2<u32>(seed_lo, seed_hi), vec2<u32>(off_lo, off_hi));
    var k = 0.0;
    if (count * p < 10.0) {
        // Sums of geometric gaps between successes
        let l = select(log(1.0 - p), -p * (1.0 + p * (0.5 + p / 3.0)), p < 1e-2);
        var at = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let w = rng_next(&r);
            var done = false;
            for (var j = 0u; j < 4u; j++) {
                at += ceil(log(u01_open0(w[j])) / l);
                if (at > count) { done = true; break; }
                k += 1.0;
            }
            if (done) { break; }
        }
    } else {
        // Hormann's transformed rejection (BTRS)
        let spq = sqrt(count * p * (1.0 - p));
        let b = 1.15 + 2.53 * spq;
        let a = -0.0873 + 0.0248 * b + 0.01 * p;
        let c = count * p + 0.5;
        let vr = 0.92 - 4.2 / b;
        let alpha = (2.83 + 5.1 / b) * spq;
        let mode = binomial_logp(floor((count + 1.0) * p), count, p);
        k = floor(count * p);
        for (var i = 0u; i < 64u; i++) {
            let w = rng_next(&r);
            let u = u01(w.x) - 0.5;
            let v = u01_open0(w.y);
            let us = 0.5 - abs(u);
            let x = floor((2.0 * a / max(us, 1e-9) + b) * u + c);
            if (us >= 0.07 && v <= vr) { k = x; break; }
            if (x < 0.0 || x > count) { continue; }
            var lp = 0.0;
            if (x < 0.5) { lp = count * log(1.0 - p); }
            else if (x > count - 0.5) { lp = count * log(p); }
            else { lp = binomial_logp(x, count, p); }
            if (log(v * alpha / (a / (us * us) + b)) <= lp - mode) { k = x; break; }
        }
    }
    return select(k, count - k, flip);
}
)";
            return s;
        }

        Tensor sample_from(const Tensor &param, const std::optional<at::Generator> &gen, const char *name, const char *code)
        {
            Tensor out = at::empty(param.sizes(), param.options().dtype(at::kFloat));
            rng_fill(out, gen, name, code, "", {}, CT::F32, param.to(at::kFloat), &rejection_wgsl());
            return out.to(param.scalar_type());
        }
        Tensor standard_gamma_fn(const Tensor &self, std::optional<at::Generator> gen)
        {
            if (!gpu_dtypes_ok({self}))
                return WEBGPU_FALLBACK0(_standard_gamma)(self, gen);
            return sample_from(self, gen, "standard_gamma", "std_gamma(x0, " RNG_ARGS ")");
        }
        Tensor poisson_fn(const Tensor &self, std::optional<at::Generator> gen)
        {
            if (!gpu_dtypes_ok({self}))
                return WEBGPU_FALLBACK0(poisson)(self, gen);
            return sample_from(self, gen, "poisson", "poisson(x0, " RNG_ARGS ")");
        }
        Tensor binomial_fn(const Tensor &count, const Tensor &prob, std::optional<at::Generator> gen)
        {
            if (!gpu_dtypes_ok({count, prob}))
                return WEBGPU_FALLBACK0(binomial)(count, prob, gen);
            Tensor out = at::empty(at::infer_size(count.sizes(), prob.sizes()), count.options().dtype(at::kFloat));
            rng_fill(out, gen, "binomial", "binomial(x0, x1, " RNG_ARGS ")", "", {}, CT::F32, count.to(at::kFloat).expand_as(out), &rejection_wgsl(),
                     prob.to(at::kFloat).expand_as(out));
            return out.to(count.scalar_type());
        }
        Tensor sample_dirichlet_fn(const Tensor &self, std::optional<at::Generator> gen)
        {
            if (!gpu_dtypes_ok({self}))
                return WEBGPU_FALLBACK0(_sample_dirichlet)(self, gen);
            Tensor g = standard_gamma_fn(self, gen);
            return g / g.sum(-1, /*keepdim=*/true);
        }

        // ------------------------------------------ normal(mean, std)
        void device_assert_not(const Tensor &cond, uint32_t code);

        // out = mean + std * N(0, 1), shapes broadcast
        Tensor &normal_into(Tensor &out, at::IntArrayRef size, const std::function<Tensor(Tensor &)> &scale, std::optional<at::Generator> gen)
        {
            at::native::resize_output(out, size);
            Tensor z = at::empty(size, out.options());
            normal_fn(z, 0.0, 1.0, gen);
            return out.copy_(scale(z));
        }
        void check_std(const Tensor &std)
        {
            TORCH_CHECK(!std.is_complex(), "normal expects standard deviation to be non-complex");
            // Reported at the next synchronization, like multinomial's checks.
            if (std.numel() > 0 && wgsl::is_compute_dtype(std.scalar_type()))
                device_assert_not((std < 0).any(), core::kErrorInvalidDistribution);
        }
        Tensor &normal_tf_out(const Tensor &mean, double std, std::optional<at::Generator> gen, Tensor &out)
        {
            TORCH_CHECK(std >= 0.0, "normal expects std >= 0.0, but found std ", std);
            return normal_into(out, mean.sizes(), [&](Tensor &z)
                               { return z.mul_(std).add_(mean); }, gen);
        }
        Tensor &normal_ft_out(double mean, const Tensor &std, std::optional<at::Generator> gen, Tensor &out)
        {
            check_std(std);
            return normal_into(out, std.sizes(), [&](Tensor &z)
                               { return z.mul_(std).add_(mean); }, gen);
        }
        Tensor &normal_tt_out(const Tensor &mean, const Tensor &std, std::optional<at::Generator> gen, Tensor &out)
        {
            check_std(std);
            return normal_into(out, at::infer_size(mean.sizes(), std.sizes()), [&](Tensor &z)
                               { return z.mul_(std).add_(mean); }, gen);
        }
        Tensor normal_tf_fn(const Tensor &mean, double std, std::optional<at::Generator> gen)
        {
            Tensor out = at::empty({0}, mean.options());
            return normal_tf_out(mean, std, gen, out);
        }
        Tensor normal_ft_fn(double mean, const Tensor &std, std::optional<at::Generator> gen)
        {
            Tensor out = at::empty({0}, std.options());
            return normal_ft_out(mean, std, gen, out);
        }
        Tensor normal_tt_fn(const Tensor &mean, const Tensor &std, std::optional<at::Generator> gen)
        {
            Tensor out = at::empty({0}, mean.options());
            return normal_tt_out(mean, std, gen, out);
        }

        // ------------------------------------------ randperm, rrelu
        // The order of random 32-bit keys.
        Tensor &randperm_out_fn(int64_t n, std::optional<at::Generator> gen, Tensor &out)
        {
            TORCH_CHECK(n >= 0, "n must be non-negative, got", n);
            at::native::resize_output(out, {n});
            if (n == 0)
                return out;
            Tensor keys = at::empty({n}, out.options().dtype(at::kInt));
            random_from_fn(keys, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), gen);
            return out.copy_(keys.argsort());
        }

        Tensor &rrelu_out_fn(const Tensor &self, Tensor &noise, const Scalar &lower, const Scalar &upper, bool training,
                             std::optional<at::Generator> gen, Tensor &out)
        {
            TORCH_CHECK(self.sym_sizes() == noise.sym_sizes(), "noise tensor shape must match self tensor shape. Got self.shape = ",
                        self.sym_sizes(), " noise.shape = ", noise.sym_sizes());
            if (!training)
                return at::leaky_relu_out(out, self, (lower.toDouble() + upper.toDouble()) / 2);
            uniform_fn(noise, lower.toDouble(), upper.toDouble(), gen);
            Tensor positive = self > 0;
            noise.masked_fill_(positive, 1);
            at::native::resize_output(out, self.sizes());
            return out.copy_(self * noise);
        }
        Tensor rrelu_fn(const Tensor &self, Tensor &noise, const Scalar &lower, const Scalar &upper, bool training,
                        std::optional<at::Generator> gen)
        {
            Tensor out = at::empty({0}, self.options());
            return rrelu_out_fn(self, noise, lower, upper, training, gen, out);
        }
        Tensor &rrelu_inplace_fn(Tensor &self, Tensor &noise, const Scalar &lower, const Scalar &upper, bool training,
                                 std::optional<at::Generator> gen)
        {
            return rrelu_out_fn(self, noise, lower, upper, training, gen, self);
        }
#undef RNG_ARGS

        // Raises error bit `code` on the device (reported at the next sync)
        // when the 0-dim bool tensor `cond` is true: CUDA-style async check.
        void device_assert_not(const Tensor &cond, uint32_t code)
        {
            static const std::string src = R"(
struct Params { off: u32, code: u32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read> bc: array<u32>;
@group(0) @binding(1) var<storage, read_write> flag: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> P: Params;
@compute @workgroup_size(1)
fn main() {
    let w = bc[P.off / 4u];
    if (((w >> ((P.off % 4u) * 8u)) & 0xffu) != 0u) { atomicOr(&flag[0], P.code); }
}
)";
            const auto &pipeline = core::get_pipeline(src, "device_assert");
            const auto w = core::window_of(cond);
            uint32_t params[4] = {w.offset, code, 0, 0};
            core::Grid g;
            core::launch(pipeline, {w.binding, {core::Stream::get().index_error_flag()}}, params, sizeof(params), g);
        }

        // multinomial: categories sampled per row of `self` ([C] or [R, C]).
        //  - one sample / without replacement: the exponential race
        //    argtopk(p / E), E ~ Exp(1) (as CPU / CUDA do);
        //  - with replacement: inverse CDF through cumsum + searchsorted.
        Tensor &multinomial_out_fn(const Tensor &self, int64_t n_sample, bool replacement,
                                   std::optional<at::Generator> gen, Tensor &result)
        {
            TORCH_CHECK(result.device() == self.device(), "multinomial arguments must have the same device");
            TORCH_CHECK(self.dim() > 0 && self.dim() <= 2, "prob_dist must be 1 or 2 dim");
            TORCH_CHECK(at::isFloatingType(self.scalar_type()), "multinomial only supports floating-point dtypes for input, got: ",
                        self.scalar_type());
            TORCH_CHECK(result.scalar_type() == at::kLong, "multinomial expects Long tensor out, got: ", result.scalar_type());
            TORCH_CHECK(n_sample > 0, "cannot sample n_sample <= 0 samples");
            const int64_t C = self.size(-1);
            TORCH_CHECK(replacement || n_sample <= C, "cannot sample n_sample > prob_dist.size(-1) samples without replacement");
            TORCH_CHECK(C <= (int64_t(1) << 24), "number of categories cannot exceed 2^24");
            if (!wgsl::is_compute_dtype(self.scalar_type()))
                return WEBGPU_FALLBACK(multinomial, out)(self, n_sample, replacement, gen, result);
            Tensor p = self.dim() == 1 ? self.unsqueeze(0) : self;
            const int64_t R = p.size(0);
            at::native::resize_output(result, self.dim() == 1 ? std::vector<int64_t>{n_sample} : std::vector<int64_t>{R, n_sample});
            if (result.numel() == 0)
                return result;
            Tensor pf = p.to(at::kFloat);
            // Validation, reported asynchronously (no sync per sample).
            Tensor nonzero = (pf > 0).sum(-1);
            Tensor bad = ((pf < 0) | pf.isnan() | pf.isinf()).any() | (nonzero == 0).any();
            if (!replacement)
                bad = bad | (nonzero < n_sample).any();
            device_assert_not(bad, core::kErrorInvalidDistribution);
            Tensor idx;
            if (!replacement || n_sample == 1)
            {
                Tensor e = at::empty_like(pf);
                exponential_fn(e, 1.0, gen);
                Tensor keys = pf / e;
                idx = n_sample == 1 ? keys.argmax(-1, true) : std::get<1>(keys.topk(n_sample, -1, true, true));
            }
            else
            {
                Tensor cdf = pf.cumsum(-1);
                Tensor u = at::empty({R, n_sample}, pf.options());
                uniform_fn(u, 0.0, 1.0, gen);
                u = u * cdf.narrow(-1, C - 1, 1);
                idx = at::searchsorted(cdf.contiguous(), u, /*out_int32=*/false, /*right=*/true).clamp_max_(C - 1);
            }
            result.copy_(self.dim() == 1 ? idx.view({n_sample}) : idx);
            return result;
        }
        Tensor multinomial_fn(const Tensor &self, int64_t n_sample, bool replacement, std::optional<at::Generator> gen)
        {
            Tensor result = at::empty({0}, self.options().dtype(at::kLong));
            return multinomial_out_fn(self, n_sample, replacement, gen, result);
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("multinomial", TORCH_FN(multinomial_fn));
        m.impl("_standard_gamma", TORCH_FN(standard_gamma_fn));
        m.impl("_sample_dirichlet", TORCH_FN(sample_dirichlet_fn));
        m.impl("poisson", TORCH_FN(poisson_fn));
        m.impl("binomial", TORCH_FN(binomial_fn));
        m.impl("normal.Tensor_float", TORCH_FN(normal_tf_fn));
        m.impl("normal.float_Tensor", TORCH_FN(normal_ft_fn));
        m.impl("normal.Tensor_Tensor", TORCH_FN(normal_tt_fn));
        m.impl("normal.Tensor_float_out", TORCH_FN(normal_tf_out));
        m.impl("normal.float_Tensor_out", TORCH_FN(normal_ft_out));
        m.impl("normal.Tensor_Tensor_out", TORCH_FN(normal_tt_out));
        m.impl("randperm.generator_out", TORCH_FN(randperm_out_fn));
        m.impl("rrelu_with_noise", TORCH_FN(rrelu_fn));
        m.impl("rrelu_with_noise_", TORCH_FN(rrelu_inplace_fn));
        m.impl("rrelu_with_noise.out", TORCH_FN(rrelu_out_fn));
        m.impl("multinomial.out", TORCH_FN(multinomial_out_fn));
        m.impl("uniform_", TORCH_FN(uniform_fn));
        m.impl("normal_", TORCH_FN(normal_fn));
        m.impl("log_normal_", TORCH_FN(log_normal_fn));
        m.impl("exponential_", TORCH_FN(exponential_fn));
        m.impl("geometric_", TORCH_FN(geometric_fn));
        m.impl("cauchy_", TORCH_FN(cauchy_fn));
        m.impl("bernoulli_.float", TORCH_FN(bernoulli_float_fn));
        m.impl("bernoulli_.Tensor", TORCH_FN(bernoulli_tensor_fn));
        m.impl("bernoulli", TORCH_FN(bernoulli_fn));
        m.impl("random_.from", TORCH_FN(random_from_fn));
        m.impl("random_.to", TORCH_FN(random_to_fn));
        m.impl("random_", TORCH_FN(random_fn));
        m.impl("native_dropout", TORCH_FN(native_dropout_fn));
        m.impl("native_dropout_backward", TORCH_FN(native_dropout_backward_fn));
    }
}
