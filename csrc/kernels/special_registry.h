#pragma once
// Building blocks shared by the files defining WGSL special functions.

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace torch_webgpu::kernels::special_detail
{
    // One WGSL function: the names of the functions it calls, and its source.
    struct Fn
    {
        std::vector<std::string> deps;
        std::function<std::string()> source;
    };

    // Float literal, parenthesized so it can follow any operator.
    std::string lit(double v);
    // Horner evaluation of c[0]*x^n + ... + c[n] (Cephes polevl order).
    std::string horner(const std::string &x, const std::vector<double> &c);
    // fn NAME(x: f32) -> f32: unrolled Clenshaw evaluation of a Chebyshev series.
    std::string chbevl_fn(const std::string &name, const std::vector<double> &c);

    // Adds the Bessel, Airy, orthogonal polynomial and incomplete gamma
    // functions (special_bessel.cpp) to a registry.
    std::map<std::string, Fn> with_bessel_igamma(std::map<std::string, Fn> r);
}
