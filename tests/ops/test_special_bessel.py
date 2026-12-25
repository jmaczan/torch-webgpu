"""Bessel, Airy, orthogonal polynomial and incomplete gamma functions over
wide ranges, compared with the CPU's float64 results."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
sp = torch.special
INF, NAN = float("inf"), float("nan")

POS = torch.cat([torch.logspace(-6, 0, 200), torch.linspace(1, 60, 1500)])
ALL = torch.cat([-POS.flip(0), POS])

UNARY = {
    "airy_ai": torch.linspace(-20, 12, 2000), "bessel_j0": ALL, "bessel_j1": ALL, "bessel_y0": POS, "bessel_y1": POS,
    "modified_bessel_i0": ALL, "modified_bessel_i1": ALL, "modified_bessel_k0": POS, "modified_bessel_k1": POS,
    "scaled_modified_bessel_k0": POS, "scaled_modified_bessel_k1": POS, "spherical_bessel_j0": ALL,
}


@pytest.mark.parametrize("name", UNARY)
def test_unary_range(name):
    x, f = UNARY[name], getattr(sp, name)
    torch.testing.assert_close(f(x.to("webgpu")).cpu(), f(x.double()).float(), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("name", UNARY)
def test_unary_edges(name):
    x, f = torch.tensor([0.0, -0.0, INF, -INF, NAN, -1.0]), getattr(sp, name)
    torch.testing.assert_close(f(x.to("webgpu")).cpu(), f(x), equal_nan=True)


POLYNOMIALS = [s + "chebyshev_polynomial_" + k for s in ("", "shifted_") for k in "tuvw"] + [
    "hermite_polynomial_h", "hermite_polynomial_he", "laguerre_polynomial_l", "legendre_polynomial_p"]


@pytest.mark.parametrize("name", POLYNOMIALS)
def test_polynomials(name):
    f = getattr(sp, name)
    x = torch.linspace(-1.5, 1.5, 61)[:, None]
    n = torch.arange(-1, 13, dtype=torch.float32)[None]
    torch.testing.assert_close(f(x.to("webgpu"), n.to("webgpu")).cpu(), f(x.double(), n.double()).float(), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("name", POLYNOMIALS)
def test_polynomial_overflow_and_nan(name):
    f = getattr(sp, name)
    x = torch.tensor([1.0, -1.0, 0.0, 50.0, -50.0, NAN])[:, None]
    n = torch.tensor([0.0, 1.0, 2.0, 58.0, 59.0, 60.0, 61.0, 101.0])[None]
    torch.testing.assert_close(f(x.to("webgpu"), n.to("webgpu")).cpu(), f(x, n), equal_nan=True, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", ["igamma", "igammac"])
def test_igamma(name):
    f = getattr(torch, name)
    a = torch.cat([torch.logspace(-2, 1, 40), torch.linspace(10, 1000, 80)])[:, None]
    r = torch.cat([torch.logspace(-2, 0, 40), torch.linspace(1, 4, 40)])[None]
    x = a * r
    ref = f(a.expand_as(x).double(), x.double()).float()
    torch.testing.assert_close(f(a.to("webgpu"), x.to("webgpu")).cpu(), ref, atol=1e-5, rtol=3e-4)


@pytest.mark.parametrize("name", ["igamma", "igammac"])
def test_igamma_edges(name):
    f = getattr(torch, name)
    v = torch.tensor([0.0, 1.0, 5.0, INF, -1.0, NAN])
    a, x = v[:, None].expand(6, 6), v[None].expand(6, 6)
    torch.testing.assert_close(f(a.to("webgpu"), x.to("webgpu")).cpu(), f(a, x), equal_nan=True)
