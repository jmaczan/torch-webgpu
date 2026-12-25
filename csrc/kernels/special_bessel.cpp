// WGSL Bessel, Airy, orthogonal polynomial and incomplete gamma functions,
// ported from PyTorch's float implementations (ATen/native/Math.h).

#include "kernels/special_registry.h"

#include <algorithm>

namespace torch_webgpu::kernels::special_detail
{
    namespace
    {
#include "kernels/special_tables.inc"

        // Asymptotic form for x > 5: modulus / phase rationals in 25 / x^2.
        // `cosine`: J (cos, -sin); otherwise Y (sin, +cos).
        std::string bessel_large(const std::string &order, bool cosine)
        {
            const bool zero = order == "0";
            const auto &pp = zero ? J0_PP : J1_PP, &pq = zero ? J0_PQ : J1_PQ, &qp = zero ? J0_QP : J1_QP,
                       &qq = zero ? J0_QQ : J1_QQ;
            const std::string phase = zero ? "0.785398163397448309615660845819875721" : "2.356194490192344928846982537459627163";
            return "    let z = 25.0 / (x * x);\n"
                   "    let p = " + horner("z", pp) + " / " + horner("z", pq) + ";\n"
                   "    let q = 5.0 / x * (" + horner("z", qp) + " / " + horner("z", qq) + ");\n"
                   "    let t = x - " + phase + ";\n"
                   "    return (" + (cosine ? "p * cos_f(t) - q * sin_f(t)" : "p * sin_f(t) + q * cos_f(t)") +
                   ") * 0.797884560802865355879892119868763737 / sqrt(x);\n";
        }

        std::string airy_source()
        {
            return "fn airy_ai_f(x: f32) -> f32 {\n"
                   "    if (!isfinite_f(x)) { return nan_f(); }\n"
                   "    if (x > 103.892) { return 0.0; }\n"
                   "    if (x < -2.09) {\n"
                   "        let s = sqrt(-x);\n"
                   "        let zeta = -2.0 * x * s / 3.0;\n"
                   "        let z = 1.0 / zeta;\n"
                   "        let zz = z * z;\n"
                   "        let af = " + horner("zz", AIRY_AFN) + " / " + horner("zz", AIRY_AFD) + ";\n"
                   "        let ag = " + horner("zz", AIRY_AGN) + " / " + horner("zz", AIRY_AGD) + ";\n"
                   "        let t = zeta + 0.78539816339744830961;\n"
                   "        return 0.564189583547756286948 / sqrt(s) * (sin_f(t) * (1.0 + zz * af) - cos_f(t) * (z * ag));\n"
                   "    }\n"
                   "    if (x >= 2.09) {\n"
                   "        let s = sqrt(x);\n"
                   "        let zeta = 2.0 * x * s / 3.0;\n"
                   "        let z = 1.0 / zeta;\n"
                   "        let r = " + horner("z", AIRY_AN) + " / " + horner("z", AIRY_AD) + ";\n"
                   "        return 0.564189583547756286948 * r / (2.0 * sqrt(s)) * exp(-zeta);\n"
                   "    }\n"
                   "    var f = 1.0; var g = x; var k = 1.0; var m = 1.0; var n = x;\n"
                   "    let z = x * x * x;\n"
                   "    for (var i = 0; i < 32; i++) {\n"
                   "        m = m * z; k = k + 1.0; m = m / k;\n"
                   "        n = n * z; k = k + 1.0; n = n / k; m = m / k;\n"
                   "        f = f + m; k = k + 1.0; n = n / k; g = g + n;\n"
                   "        if (!(abs(m / f) > 1.1920929e-7)) { break; }\n"
                   "    }\n"
                   "    return 0.355028053887817239260 * f - 0.258819403792806798405 * g;\n"
                   "}\n";
        }

        // K0 / K1 for x > 0; `scaled` multiplies by exp(x).
        std::string bessel_k(bool one, bool scaled)
        {
            const std::string o = one ? "1" : "0", name = std::string(scaled ? "scaled_bessel_k" : "bessel_k") + o + "_f";
            const std::string small = one ? "log(0.5 * x) * i1_f(x) + chb_k1_a(x * x - 2.0) / x"
                                          : "chb_k0_a(x * x - 2.0) - log(0.5 * x) * i0_f(x)";
            return "fn " + name + "(x: f32) -> f32 {\n"
                   "    if (isnan_f(x)) { return x; }\n"
                   "    if (x == 0.0) { return inf_f(); }\n"
                   "    if (x < 0.0) { return nan_f(); }\n"
                   "    if (isinf_f(x)) { return 0.0; }\n"
                   "    if (x <= 2.0) { return " + (scaled ? "(" + small + ") * exp(x)" : small) + "; }\n"
                   "    return " + (scaled ? "" : "exp(-x) * ") + "chb_k" + o + "_b(8.0 / x - 2.0) / sqrt(x);\n"
                   "}\n";
        }

        // Cephes asinf-based arc cosine: WGSL's acos may be off by thousands
        // of ulps, which n * acos(x) amplifies.
        const char *ACOS = R"(
fn asin_poly(x: f32, z: f32) -> f32 {
    return ((((4.2163199048e-2 * z + 2.4181311049e-2) * z + 4.5470025998e-2) * z + 7.4953002686e-2) * z + 1.6666752422e-1) * z * x + x;
}
fn acos_poly(x: f32) -> f32 {
    if (x < -0.5) { let z = 0.5 * (1.0 + x); return 3.14159265358979323846 - 2.0 * asin_poly(sqrt(z), z); }
    if (x > 0.5) { let z = 0.5 * (1.0 - x); return 2.0 * asin_poly(sqrt(z), z); }
    return 1.57079632679489661923 - asin_poly(x, x * x);
}
fn poly_order(n: f32) -> i32 { return i32(clamp(n, -1.0, 2147483520.0)); }
// The recurrence r = slope * q - k * p once q is infinite, `left` terms before
// the end: like the C++ code, inf - inf (also from k * p overflowing) and
// 0 * inf give NaN, and so does every term after the next one.
fn poly_overflow(slope: f32, q: f32, left: i32, k: f32, p: f32) -> f32 {
    if (left >= 2 || slope == 0.0) { return nan_f(); }
    let r = select(q, -q, slope < 0.0);
    if (abs(p) > 3.4028234e38 / k && signbit_f(p) == signbit_f(r)) { return nan_f(); }
    return r;
}
)";

        // Chebyshev polynomials of the four kinds. at_one / at_minus_one:
        // values at the end points; trig: closed form inside (-1, 1).
        std::string chebyshev(const std::string &kind, const std::string &at_one, const std::string &at_minus_one,
                              int min_trig, const std::string &trig, const std::string &p1)
        {
            return "fn chebyshev_" + kind + "_f(x: f32, nf: f32) -> f32 {\n"
                   "    if (isnan_f(nf)) { return nan_f(); }\n"
                   "    let n = poly_order(nf);\n"
                   "    if (n < 0) { return 0.0; }\n"
                   "    if (n == 0) { return 1.0; }\n"
                   "    if (isnan_f(x)) { return x; }\n"
                   "    let m = f32(n);\n"
                   "    let sgn = select(1.0, -1.0, (n & 1) == 1);\n"
                   "    if (x == 1.0) { return " + at_one + "; }\n"
                   "    if (x == -1.0) { return " + at_minus_one + "; }\n"
                   "    if (n > " + std::to_string(min_trig) + " && abs(x) < 1.0) {\n"
                   "        let t = acos_poly(x);\n"
                   "        return " + trig + ";\n"
                   "    }\n"
                   "    let x2 = x + x;\n"
                   "    var p = 1.0;\n"
                   "    var q = " + p1 + ";\n"
                   "    for (var k = 2; k <= n; k++) {\n"
                   "        if (!(abs(q) <= 3.4028234e38)) { return poly_overflow(x, q, n - k + 1, 1.0, p); }\n"
                   "        let r = x2 * q - p;\n"
                   "        p = q;\n"
                   "        q = r;\n"
                   "    }\n"
                   "    return q;\n"
                   "}\n";
        }

        // Three-term recurrences; `step` computes r from p, q, k.
        std::string recurrence(const std::string &name, const std::string &special, const std::string &p1,
                               const std::string &from, const std::string &cond, const std::string &inc,
                               const std::string &step, const std::string &slope)
        {
            return "fn " + name + "(x: f32, nf: f32) -> f32 {\n"
                   "    if (isnan_f(nf)) { return " + (name == "hermite_h_f" ? "0.0" : "nan_f()") + "; }\n"
                   "    let n = poly_order(nf);\n"
                   "    if (n < 0) { return 0.0; }\n" + special +
                   "    if (n == 0) { return 1.0; }\n"
                   "    if (isnan_f(x)) { return x; }\n"
                   "    var p = 1.0;\n"
                   "    var q = " + p1 + ";\n"
                   "    for (var k = " + from + "; " + cond + "; k += " + inc + ") {\n"
                   "        if (!(abs(q) <= 3.4028234e38)) { return poly_overflow(" + slope + ", q, " +
                   (inc == "2" ? "(n + n - k + 1) / 2" : "n - k") + ", f32(k), p); }\n"
                   "        let kf = f32(k);\n"
                   "        let r = " + step + ";\n"
                   "        p = q;\n"
                   "        q = r;\n"
                   "    }\n"
                   "    return q;\n"
                   "}\n";
        }

        // Regularized incomplete gamma functions (Cephes / scipy igam.c).
        std::string igamma_source()
        {
            auto reversed = [](std::vector<double> v)
            {
                std::reverse(v.begin(), v.end());
                return v;
            };
            const std::vector<const std::vector<double> *> d = {&IGAM_D0, &IGAM_D1, &IGAM_D2, &IGAM_D3, &IGAM_D4, &IGAM_D5, &IGAM_D6};
            // sum_k (sum_n d[k][n] eta^n) a^-k; a > 20 and |eta| < 0.32, so 7 x
            // 16 of the 25 x 25 double-precision terms are below f32 epsilon.
            std::string series = "        var sum = " + horner("eta", reversed(*d.back())) + ";\n";
            for (size_t k = d.size() - 1; k-- > 0;)
                series += "        sum = sum / a + " + horner("eta", reversed(*d[k])) + ";\n";
            return R"(
// log1p(x) - x without cancellation for small x.
fn log1pmx(x: f32) -> f32 {
    if (abs(x) > 0.35) { return log1p_f(x) - x; }
    var term = -x * x;
    var sum = 0.5 * term;
    for (var k = 3; k < 40; k++) {
        term = term * -x;
        let t = term / f32(k);
        sum = sum + t;
        if (!(abs(t) > 1e-8 * abs(sum))) { break; }
    }
    return sum;
}
// x^a exp(-x) / gamma(a)
fn igam_fac(a: f32, x: f32) -> f32 {
    if (abs(a - x) > 0.4 * abs(a)) {
        let ax = a * log(x) - x - lgamma_f(a);
        if (ax < -88.72283905206835) { return 0.0; }
        return exp(ax);
    }
    let g = 6.024680040776729583740234375;
    let fac = a + g - 0.5;
    var lz: f32;
    if (a > 1.0) { let y = 1.0 / a; lz = )" + horner("y", reversed(LANCZOS_NUM)) + " / " + horner("y", reversed(LANCZOS_DENOM)) +
                   "; }\n    else { lz = " + horner("a", LANCZOS_NUM) + " / " + horner("a", LANCZOS_DENOM) + R"(; }
    let res = sqrt(fac / 2.718281828459045) / lz;
    let numfac = (x - a - g + 0.5) / fac;
    return res * exp(a * log1pmx(numfac) + x * (0.5 - g) / fac);
}
fn igam_series(a: f32, x: f32) -> f32 {
    let ax = igam_fac(a, x);
    if (ax == 0.0) { return 0.0; }
    var r = a; var c = 1.0; var ans = 1.0;
    for (var i = 0; i < 2000; i++) {
        r = r + 1.0;
        c = c * (x / r);
        ans = ans + c;
        if (c <= 5.9604644775390625e-8 * ans) { break; }
    }
    return ans * ax / a;
}
fn igamc_series(a: f32, x: f32) -> f32 {
    var fac = 1.0; var sum = 0.0;
    for (var n = 1; n < 2000; n++) {
        fac = fac * (-x / f32(n));
        let term = fac / (a + f32(n));
        sum = sum + term;
        if (abs(term) <= 5.9604644775390625e-8 * abs(sum)) { break; }
    }
    let logx = log(x);
    let term = -expm1_f(a * logx - lgamma_f(1.0 + a));
    return term - exp(a * logx - lgamma_f(a)) * sum;
}
fn igamc_fraction(a: f32, x: f32) -> f32 {
    let ax = igam_fac(a, x);
    if (ax == 0.0) { return 0.0; }
    var y = 1.0 - a; var z = x + y + 1.0; var c = 0.0;
    var pkm2 = 1.0; var qkm2 = x; var pkm1 = x + 1.0; var qkm1 = z * x;
    var ans = pkm1 / qkm1;
    for (var i = 0; i < 2000; i++) {
        c = c + 1.0; y = y + 1.0; z = z + 2.0;
        let yc = y * c;
        let pk = pkm1 * z - pkm2 * yc;
        let qk = qkm1 * z - qkm2 * yc;
        var t = 1.0;
        if (qk != 0.0) { let r = pk / qk; t = abs((ans - r) / r); ans = r; }
        pkm2 = pkm1; pkm1 = pk; qkm2 = qkm1; qkm1 = qk;
        if (abs(pk) > 16777216.0) {
            pkm2 = pkm2 * 5.9604644775390625e-8; pkm1 = pkm1 * 5.9604644775390625e-8;
            qkm2 = qkm2 * 5.9604644775390625e-8; qkm1 = qkm1 * 5.9604644775390625e-8;
        }
        if (t <= 5.9604644775390625e-8) { break; }
    }
    return ans * ax;
}
fn igam_asymptotic(a: f32, x: f32, sgn: f32) -> f32 {
    let sigma = (x - a) / a;
    var eta = sqrt(max(-2.0 * log1pmx(sigma), 0.0));
    if (sigma < 0.0) { eta = -eta; }
    let res = 0.5 * erfc_f(sgn * eta * sqrt(a / 2.0));
)" + series + R"(    return res + sgn * exp(-0.5 * a * eta * eta) * sum / sqrt(6.283185307179586 * a);
}
// 0: boundary handled, value in y; 1: general.
fn igam_boundary(a: f32, x: f32) -> vec2<f32> {
    if (!isnan_f(a) && a == 0.0) { return vec2<f32>(0.0, 1.0); }
    if (!isnan_f(x) && x == 0.0) { return vec2<f32>(0.0, 0.0); }
    if (isinf_f(a)) { return vec2<f32>(0.0, 0.0); }
    if (isinf_f(x)) { return vec2<f32>(0.0, 1.0); }
    return vec2<f32>(1.0, 0.0);
}
fn igam_invalid(a: f32, x: f32) -> bool {
    // As the C++ code, a boundary value of one argument wins over a NaN in
    // the other.
    if (isnan_f(a)) { return !(x == 0.0 || isinf_f(x)) || x < 0.0; }
    if (isnan_f(x)) { return !isinf_f(a) || a < 0.0; }
    return x < 0.0 || a < 0.0 || (a == 0.0 && x == 0.0) || (isinf_f(a) && isinf_f(x));
}
fn igam_near(a: f32, x: f32) -> bool {
    let d = abs(x - a) / a;
    return (a > 20.0 && a < 200.0 && d < 0.3) || (a > 200.0 && d < 4.5 / sqrt(a));
}
fn igammac_f(a: f32, x: f32) -> f32 {
    if (igam_invalid(a, x)) { return nan_f(); }
    let b = igam_boundary(a, x);
    if (b.x == 0.0) { return 1.0 - b.y; }
    if (igam_near(a, x)) { return igam_asymptotic(a, x, 1.0); }
    var lower: bool;
    if (x > 1.1) {
        if (x >= a) { return igamc_fraction(a, x); }
        lower = true;
    } else if (x <= 0.5) { lower = -0.4 / log(x) < a; }
    else { lower = x * 1.1 < a; }
    if (lower) { return 1.0 - igam_series(a, x); }
    return igamc_series(a, x);
}
fn igamma_f(a: f32, x: f32) -> f32 {
    if (igam_invalid(a, x)) { return nan_f(); }
    let b = igam_boundary(a, x);
    if (b.x == 0.0) { return b.y; }
    if (igam_near(a, x)) { return igam_asymptotic(a, x, -1.0); }
    if (x > 1.0 && x > a) { return 1.0 - igammac_f(a, x); }
    return igam_series(a, x);
}
)";
        }
    }

    std::map<std::string, Fn> with_bessel_igamma(std::map<std::string, Fn> r)
    {
        r["airy_ai_f"] = {{}, airy_source};
        r["bessel_j0_f"] = {{}, []
                            { return "fn bessel_j0_f(xin: f32) -> f32 {\n"
                                     "    if (!isfinite_f(xin)) { return nan_f(); }\n"
                                     "    let x = abs(xin);\n"
                                     "    if (x <= 5.0) {\n"
                                     "        let z = x * x;\n"
                                     "        if (x < 0.00001) { return 1.0 - z / 4.0; }\n"
                                     "        return (z - 5.78318596294678452118e+00) * (z - 3.04712623436620863991e+01) * " +
                                         horner("z", J0_RP) + " / " + horner("z", J0_RQ) + ";\n    }\n" + bessel_large("0", true) + "}\n"; }};
        r["bessel_j1_f"] = {{}, []
                            { return "fn bessel_j1_pos(x: f32) -> f32 {\n"
                                     "    if (x <= 5.0) {\n"
                                     "        let z = x * x;\n"
                                     "        return " + horner("z", J1_RP) + " / " + horner("z", J1_RQ) +
                                         " * x * (z - 1.46819706421238932572e+01) * (z - 4.92184563216946036703e+01);\n    }\n" +
                                         bessel_large("1", true) + "}\n"
                                     "fn bessel_j1_f(x: f32) -> f32 {\n"
                                     "    if (!isfinite_f(x)) { return nan_f(); }\n"
                                     "    let r = bessel_j1_pos(abs(x));\n"
                                     "    return select(r, -r, x < 0.0);\n}\n"; }};
        const std::string y_domain = "    if (!isfinite_f(x)) { return nan_f(); }\n"
                                     "    if (x == 0.0) { return -inf_f(); }\n"
                                     "    if (x < 0.0) { return nan_f(); }\n";
        r["bessel_y0_f"] = {{"bessel_j0_f"}, [y_domain]
                            { return "fn bessel_y0_f(x: f32) -> f32 {\n" + y_domain +
                                     "    if (x <= 5.0) {\n"
                                     "        let z = x * x;\n"
                                     "        return " + horner("z", Y0_YP) + " / " + horner("z", Y0_YQ) +
                                     " + 0.636619772367581343075535053490057448 * log(x) * bessel_j0_f(x);\n    }\n" +
                                     bessel_large("0", false) + "}\n"; }};
        r["bessel_y1_f"] = {{"bessel_j1_f"}, [y_domain]
                            { return "fn bessel_y1_f(x: f32) -> f32 {\n" + y_domain +
                                     "    if (x <= 5.0) {\n"
                                     "        let z = x * x;\n"
                                     "        return x * (" + horner("z", Y1_YP) + " / " + horner("z", Y1_YQ) +
                                     ") + 0.636619772367581343075535053490057448 * (bessel_j1_f(x) * log(x) - 1.0 / x);\n    }\n" +
                                     bessel_large("1", false) + "}\n"; }};
        r["chb_k0"] = {{"i0_f"}, []
                       { return chbevl_fn("chb_k0_a", K0_A) + chbevl_fn("chb_k0_b", K0_B); }};
        r["chb_k1"] = {{"i1_f"}, []
                       { return chbevl_fn("chb_k1_a", K1_A) + chbevl_fn("chb_k1_b", K1_B); }};
        r["bessel_k0_f"] = {{"chb_k0"}, []
                            { return bessel_k(false, false); }};
        r["bessel_k1_f"] = {{"chb_k1"}, []
                            { return bessel_k(true, false); }};
        r["scaled_bessel_k0_f"] = {{"chb_k0"}, []
                                   { return bessel_k(false, true); }};
        r["scaled_bessel_k1_f"] = {{"chb_k1"}, []
                                   { return bessel_k(true, true); }};
        r["spherical_bessel_j0_f"] = {{}, []
                                      { return std::string(R"(
fn spherical_bessel_j0_f(x: f32) -> f32 {
    if (isnan_f(x)) { return x; }
    if (isinf_f(x)) { return 0.0; }
    if (abs(x) < 0.5) {
        let z = x * x;
        return 1.0 + z * (-1.0 / 6.0 + z * (1.0 / 120.0 + z * (-1.0 / 5040.0 + z * (1.0 / 362880.0))));
    }
    return sin_f(x) / x;
}
)"); }};
        r["poly_base"] = {{}, []
                          { return std::string(ACOS); }};
        r["chebyshev_t_f"] = {{"poly_base"}, []
                              { return chebyshev("t", "1.0", "sgn", 6, "cos_f(m * t)", "x"); }};
        r["chebyshev_u_f"] = {{"poly_base"}, []
                              { return chebyshev("u", "m + 1.0", "sgn * (m + 1.0)", 8, "sin_f((m + 1.0) * t) / sin_f(t)", "x + x"); }};
        r["chebyshev_v_f"] = {{"poly_base"}, []
                              { return chebyshev("v", "1.0", "sgn * (m + m + 1.0)", 8, "cos_f((m + 0.5) * t) / cos_f(0.5 * t)", "x + x - 1.0"); }};
        r["chebyshev_w_f"] = {{"poly_base"}, []
                              { return chebyshev("w", "m + m + 1.0", "sgn", 8, "sin_f((m + 0.5) * t) / sin_f(0.5 * t)", "x + x + 1.0"); }};
        const std::string limit = "    if (n > 128) { return nan_f(); }\n";
        r["hermite_h_f"] = {{"poly_base"}, [limit]
                            { return recurrence("hermite_h_f", limit, "x + x", "2", "k < n + n", "2", "(x + x) * q - kf * p", "x"); }};
        r["hermite_he_f"] = {{"poly_base"}, [limit]
                             { return recurrence("hermite_he_f", limit, "x", "1", "k < n", "1", "x * q - kf * p", "x"); }};
        // Orders past 2^20 would stall the device for seconds: NaN.
        const std::string cap = "    if (n > 1048576) { return nan_f(); }\n";
        r["laguerre_l_f"] = {{"poly_base"}, [cap]
                             { return recurrence("laguerre_l_f", "    if (x == 0.0) { return 1.0; }\n" + cap, "1.0 - x", "1", "k < n", "1",
                                                 "((kf + kf + (1.0 - x)) * q - kf * p) / (kf + 1.0)", "-x"); }};
        r["legendre_p_f"] = {{"poly_base"}, [cap]
                             { return recurrence("legendre_p_f",
                                                 "    if (abs(x) == 1.0) { return select(1.0, -1.0, x < 0.0 && (n & 1) == 1); }\n" + cap, "x",
                                                 "1", "k < n", "1", "((kf + kf + 1.0) * x * q - kf * p) / (kf + 1.0)", "x"); }};
        r["igamma_f"] = {{"lgamma_f"}, igamma_source};
        return r;
    }
}
