// Bessel, Airy, orthogonal polynomial and incomplete gamma ops
// (WGSL in kernels/special_bessel.cpp).

#include <ATen/ATen.h>
#include <ATen/ops/igamma_meta.h>
#include <ATen/ops/igammac_meta.h>
#include <ATen/ops/special_airy_ai_meta.h>
#include <ATen/ops/special_bessel_j0_meta.h>
#include <ATen/ops/special_bessel_j1_meta.h>
#include <ATen/ops/special_bessel_y0_meta.h>
#include <ATen/ops/special_bessel_y1_meta.h>
#include <ATen/ops/special_modified_bessel_i0_meta.h>
#include <ATen/ops/special_modified_bessel_i1_meta.h>
#include <ATen/ops/special_modified_bessel_k0_meta.h>
#include <ATen/ops/special_modified_bessel_k1_meta.h>
#include <ATen/ops/special_scaled_modified_bessel_k0_meta.h>
#include <ATen/ops/special_scaled_modified_bessel_k1_meta.h>
#include <ATen/ops/special_spherical_bessel_j0_meta.h>
#include <ATen/ops/special_chebyshev_polynomial_t_meta.h>
#include <ATen/ops/special_chebyshev_polynomial_u_meta.h>
#include <ATen/ops/special_chebyshev_polynomial_v_meta.h>
#include <ATen/ops/special_chebyshev_polynomial_w_meta.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_t_meta.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_u_meta.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_v_meta.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_w_meta.h>
#include <ATen/ops/special_hermite_polynomial_h_meta.h>
#include <ATen/ops/special_hermite_polynomial_he_meta.h>
#include <ATen/ops/special_laguerre_polynomial_l_meta.h>
#include <ATen/ops/special_legendre_polynomial_p_meta.h>
#include <torch/library.h>

#include "ops/pointwise_common.h"

namespace torch_webgpu::ops
{
    namespace
    {
        Opts uses(std::vector<std::string> fns) { return Opts{.special = std::move(fns)}; }

#define WG_SPECIAL1(NAME, FN)                                                                                    \
    WG_OP2(NAME, structured_##NAME, K(#NAME, {FN "(x0)"}, uses({FN})), , , WEBGPU_FALLBACK0(NAME), \
           WEBGPU_FALLBACK(NAME, out))
#define WG_SPECIAL2(NAME, EXPR, FN)                                                                              \
    WG_OP2(NAME, structured_##NAME, K(#NAME, {EXPR}, uses({FN})), P1(const Tensor &, other), A1(other),          \
           WEBGPU_FALLBACK0(NAME), WEBGPU_FALLBACK(NAME, out))

        WG_SPECIAL1(special_airy_ai, "airy_ai_f")
        WG_SPECIAL1(special_bessel_j0, "bessel_j0_f")
        WG_SPECIAL1(special_bessel_j1, "bessel_j1_f")
        WG_SPECIAL1(special_bessel_y0, "bessel_y0_f")
        WG_SPECIAL1(special_bessel_y1, "bessel_y1_f")
        WG_SPECIAL1(special_modified_bessel_i0, "i0_f")
        WG_SPECIAL1(special_modified_bessel_i1, "i1_f")
        WG_SPECIAL1(special_modified_bessel_k0, "bessel_k0_f")
        WG_SPECIAL1(special_modified_bessel_k1, "bessel_k1_f")
        WG_SPECIAL1(special_scaled_modified_bessel_k0, "scaled_bessel_k0_f")
        WG_SPECIAL1(special_scaled_modified_bessel_k1, "scaled_bessel_k1_f")
        WG_SPECIAL1(special_spherical_bessel_j0, "spherical_bessel_j0_f")
        WG_SPECIAL2(special_chebyshev_polynomial_t, "chebyshev_t_f(x0, x1)", "chebyshev_t_f")
        WG_SPECIAL2(special_chebyshev_polynomial_u, "chebyshev_u_f(x0, x1)", "chebyshev_u_f")
        WG_SPECIAL2(special_chebyshev_polynomial_v, "chebyshev_v_f(x0, x1)", "chebyshev_v_f")
        WG_SPECIAL2(special_chebyshev_polynomial_w, "chebyshev_w_f(x0, x1)", "chebyshev_w_f")
        WG_SPECIAL2(special_shifted_chebyshev_polynomial_t, "chebyshev_t_f(x0 + x0 - 1.0, x1)", "chebyshev_t_f")
        WG_SPECIAL2(special_shifted_chebyshev_polynomial_u, "chebyshev_u_f(x0 + x0 - 1.0, x1)", "chebyshev_u_f")
        WG_SPECIAL2(special_shifted_chebyshev_polynomial_v, "chebyshev_v_f(x0 + x0 - 1.0, x1)", "chebyshev_v_f")
        WG_SPECIAL2(special_shifted_chebyshev_polynomial_w, "chebyshev_w_f(x0 + x0 - 1.0, x1)", "chebyshev_w_f")
        WG_SPECIAL2(special_hermite_polynomial_h, "hermite_h_f(x0, x1)", "hermite_h_f")
        WG_SPECIAL2(special_hermite_polynomial_he, "hermite_he_f(x0, x1)", "hermite_he_f")
        WG_SPECIAL2(special_laguerre_polynomial_l, "laguerre_l_f(x0, x1)", "laguerre_l_f")
        WG_SPECIAL2(special_legendre_polynomial_p, "legendre_p_f(x0, x1)", "legendre_p_f")

        WG_OP3(igamma, structured_igamma, K("igamma", {"igamma_f(x0, x1)"}, uses({"igamma_f"})), P1(const Tensor &, other),
               A1(other), WEBGPU_FALLBACK0(igamma), WEBGPU_FALLBACK(igamma, out), WEBGPU_FALLBACK0(igamma_))
        WG_OP3(igammac, structured_igammac, K("igammac", {"igammac_f(x0, x1)"}, uses({"igamma_f"})),
               P1(const Tensor &, other), A1(other), WEBGPU_FALLBACK0(igammac), WEBGPU_FALLBACK(igammac, out),
               WEBGPU_FALLBACK0(igammac_))
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
#define WG_REG(NAME)                       \
    m.impl(#NAME, TORCH_FN(NAME##_fn)); \
    m.impl(#NAME ".out", TORCH_FN(NAME##_out_fn));
        WG_REG(special_airy_ai)
        WG_REG(special_bessel_j0)
        WG_REG(special_bessel_j1)
        WG_REG(special_bessel_y0)
        WG_REG(special_bessel_y1)
        WG_REG(special_modified_bessel_i0)
        WG_REG(special_modified_bessel_i1)
        WG_REG(special_modified_bessel_k0)
        WG_REG(special_modified_bessel_k1)
        WG_REG(special_scaled_modified_bessel_k0)
        WG_REG(special_scaled_modified_bessel_k1)
        WG_REG(special_spherical_bessel_j0)
        WG_REG(special_chebyshev_polynomial_t)
        WG_REG(special_chebyshev_polynomial_u)
        WG_REG(special_chebyshev_polynomial_v)
        WG_REG(special_chebyshev_polynomial_w)
        WG_REG(special_shifted_chebyshev_polynomial_t)
        WG_REG(special_shifted_chebyshev_polynomial_u)
        WG_REG(special_shifted_chebyshev_polynomial_v)
        WG_REG(special_shifted_chebyshev_polynomial_w)
        WG_REG(special_hermite_polynomial_h)
        WG_REG(special_hermite_polynomial_he)
        WG_REG(special_laguerre_polynomial_l)
        WG_REG(special_legendre_polynomial_p)
        WG_REG_UNARY(m, igamma)
        WG_REG_UNARY(m, igammac)
#undef WG_REG
    }
}
