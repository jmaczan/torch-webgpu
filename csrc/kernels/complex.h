#pragma once
// WGSL complex arithmetic on c64 = vec2<f32>(re, im), appended after
// math_wgsl() by kernels computing in CT::C64.

#include <string>

namespace torch_webgpu::kernels
{
    inline const std::string &complex_wgsl()
    {
        static const std::string s = R"(
fn c_conj(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y); }
fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn c_isnan(a: vec2<f32>) -> bool { return isnan_f(a.x) || isnan_f(a.y); }
fn c_eq(a: vec2<f32>, b: vec2<f32>) -> bool { return !ne_f(a.x, b.x) && !ne_f(a.y, b.y); }
// Smith's algorithm, as c10::complex.
fn c_div(n: vec2<f32>, d: vec2<f32>) -> vec2<f32> {
    if (abs(d.x) >= abs(d.y)) {
        if (d.x == 0.0 && d.y == 0.0) { return vec2<f32>(n.x / abs(d.x), n.y / abs(d.y)); }
        let r = d.y / d.x;
        let s = 1.0 / (d.x + d.y * r);
        return vec2<f32>((n.x + n.y * r) * s, (n.y - n.x * r) * s);
    }
    let r = d.x / d.y;
    let s = 1.0 / (d.x * r + d.y);
    return vec2<f32>((n.x * r + n.y) * s, (n.y * r - n.x) * s);
}
fn c_abs(a: vec2<f32>) -> f32 { return hypot_f(a.x, a.y); }
fn c_angle(a: vec2<f32>) -> f32 {
    if (c_isnan(a)) { return nan_f(); }
    if (a.y == 0.0) { return copysign_f(select(0.0, 3.14159265358979323846, signbit_f(a.x)), a.y); }
    return atan2(a.y, a.x);
}
fn c_polar(r: f32, t: f32) -> vec2<f32> { return vec2<f32>(r * cos_f(t), r * sin_f(t)); }
fn c_sgn(a: vec2<f32>) -> vec2<f32> {
    if (a.x == 0.0 && a.y == 0.0) { return vec2<f32>(0.0, 0.0); }
    return a / c_abs(a);
}
fn c_exp(a: vec2<f32>) -> vec2<f32> {
    let e = exp(a.x);
    if (a.y == 0.0) { return vec2<f32>(e, a.y); }
    return vec2<f32>(e * cos_f(a.y), e * sin_f(a.y));
}
fn c_expm1(a: vec2<f32>) -> vec2<f32> {
    let h = sin_f(0.5 * a.y);
    return vec2<f32>(expm1_f(a.x) * cos_f(a.y) - 2.0 * h * h, exp(a.x) * sin_f(a.y));
}
// log|a| without cancellation near |a| = 1.
fn c_logabs(a: vec2<f32>) -> f32 {
    let m = max(abs(a.x), abs(a.y));
    let n = min(abs(a.x), abs(a.y));
    if (m > 0.5 && m < 1.5) { return 0.5 * log1p_f((m - 1.0) * (m + 1.0) + n * n); }
    return log(c_abs(a));
}
fn c_log(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(c_logabs(a), c_angle(a)); }
fn c_log1p(a: vec2<f32>) -> vec2<f32> {
    let u = vec2<f32>(1.0 + a.x, a.y);
    if (abs(a.x) < 0.5 && abs(a.y) < 0.5) { return vec2<f32>(0.5 * log1p_f(a.x * (2.0 + a.x) + a.y * a.y), c_angle(u)); }
    return c_log(u);
}
fn c_sqrt(a: vec2<f32>) -> vec2<f32> {
    if (a.x == 0.0 && a.y == 0.0) { return vec2<f32>(0.0, a.y); }
    let t = sqrt(0.5 * abs(a.x) + 0.5 * c_abs(a));
    if (a.x >= 0.0) { return vec2<f32>(t, a.y / (2.0 * t)); }
    return vec2<f32>(abs(a.y) / (2.0 * t), copysign_f(t, a.y));
}
fn c_recip(a: vec2<f32>) -> vec2<f32> { return c_div(vec2<f32>(1.0, 0.0), a); }
fn c_pow(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (b.x == 0.0 && b.y == 0.0) { return vec2<f32>(1.0, 0.0); }
    if (a.x == 0.0 && a.y == 0.0) { return vec2<f32>(0.0, 0.0); }
    // Small integer powers by repeated multiplication.
    if (b.y == 0.0 && b.x == trunc(b.x) && abs(b.x) <= 64.0) {
        var e = u32(abs(b.x));
        var base = a;
        var r = vec2<f32>(1.0, 0.0);
        loop {
            if ((e & 1u) == 1u) { r = c_mul(r, base); }
            e = e >> 1u;
            if (e == 0u) { break; }
            base = c_mul(base, base);
        }
        if (b.x < 0.0) { return c_recip(r); }
        return r;
    }
    return c_exp(c_mul(b, c_log(a)));
}
fn sinh_acc(x: f32) -> f32 {
    let a = abs(x);
    if (a > 40.0) { return copysign_f(exp(a - 0.6931471805599453), x); }
    let e = expm1_f(a);
    return copysign_f(0.5 * (e + e / (e + 1.0)), x);
}
fn cosh_acc(x: f32) -> f32 {
    let a = abs(x);
    if (a > 40.0) { return exp(a - 0.6931471805599453); }
    let e = exp(a);
    return 0.5 * (e + 1.0 / e);
}
fn asinh_acc(x: f32) -> f32 {
    let a = abs(x);
    if (a > 1e4) { return copysign_f(log(a) + 0.6931471805599453, x); }
    return copysign_f(log1p_f(a + a * a / (1.0 + sqrt(1.0 + a * a))), x);
}
fn c_sin(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(sin_f(a.x) * cosh_acc(a.y), cos_f(a.x) * sinh_acc(a.y)); }
fn c_cos(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(cos_f(a.x) * cosh_acc(a.y), -sin_f(a.x) * sinh_acc(a.y)); }
fn c_tan(a: vec2<f32>) -> vec2<f32> {
    if (abs(a.y) > 12.0) {
        return vec2<f32>(4.0 * sin_f(a.x) * cos_f(a.x) * exp(-2.0 * abs(a.y)), copysign_f(1.0, a.y));
    }
    let c = cos_f(a.x);
    let sh = sinh_acc(a.y);
    let d = c * c + sh * sh;
    return vec2<f32>(sin_f(a.x) * c / d, sh * cosh_acc(a.y) / d);
}
// f(i z) relations; _i(z) = i z, _mi(z) = -i z.
fn c_i(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(-a.y, a.x); }
fn c_mi(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.y, -a.x); }
fn c_sinh(a: vec2<f32>) -> vec2<f32> { return c_mi(c_sin(c_i(a))); }
fn c_cosh(a: vec2<f32>) -> vec2<f32> { return c_cos(c_i(a)); }
fn c_tanh(a: vec2<f32>) -> vec2<f32> { return c_mi(c_tan(c_i(a))); }
// Kahan, "Branch cuts for complex elementary functions".
fn c_asin(a: vec2<f32>) -> vec2<f32> {
    let p = c_sqrt(vec2<f32>(1.0 - a.x, -a.y));
    let q = c_sqrt(vec2<f32>(1.0 + a.x, a.y));
    return vec2<f32>(atan2(a.x, p.x * q.x - p.y * q.y), asinh_acc(p.x * q.y - p.y * q.x));
}
fn c_acos(a: vec2<f32>) -> vec2<f32> {
    let p = c_sqrt(vec2<f32>(1.0 - a.x, -a.y));
    let q = c_sqrt(vec2<f32>(1.0 + a.x, a.y));
    return vec2<f32>(2.0 * atan2(p.x, q.x), asinh_acc(q.x * p.y - q.y * p.x));
}
fn c_acosh(a: vec2<f32>) -> vec2<f32> {
    let p = c_sqrt(vec2<f32>(a.x - 1.0, a.y));
    let q = c_sqrt(vec2<f32>(a.x + 1.0, a.y));
    return vec2<f32>(asinh_acc(p.x * q.x + p.y * q.y), 2.0 * atan2(p.y, q.x));
}
fn c_atanh(a: vec2<f32>) -> vec2<f32> {
    let m = 1.0 - a.x;
    return vec2<f32>(0.25 * log1p_f(4.0 * a.x / (m * m + a.y * a.y)), 0.5 * atan2(2.0 * a.y, m * (1.0 + a.x) - a.y * a.y));
}
fn c_asinh(a: vec2<f32>) -> vec2<f32> { return c_i(c_asin(c_mi(a))); }
fn c_atan(a: vec2<f32>) -> vec2<f32> { return c_mi(c_atanh(c_i(a))); }
fn c_sigmoid(a: vec2<f32>) -> vec2<f32> { let e = c_exp(-a); return c_recip(vec2<f32>(1.0 + e.x, e.y)); }
)";
        return s;
    }
}
