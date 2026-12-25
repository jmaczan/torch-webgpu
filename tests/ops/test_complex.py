"""complex64: arithmetic, lazy conjugates, matrix products, reductions."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback


def c(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


def same(f, *ts, tol=1e-4):
    torch.testing.assert_close(f(*[t.to("webgpu") for t in ts]).cpu(), f(*ts), atol=tol, rtol=tol)


@pytest.mark.parametrize("f", [torch.vdot, torch.dot, torch.linalg.vecdot, lambda a, b: torch.vdot(a.conj(), b),
                               lambda a, b: torch.dot(a, b.conj())])
def test_dot(f):
    """vdot used to run MKL on device pointers and crash."""
    same(f, c(33), c(33))


@pytest.mark.parametrize("ca", [False, True])
@pytest.mark.parametrize("cb", [False, True])
def test_matmul_conj(ca, cb):
    def f(a, b):
        return (a.mH if ca else a) @ (b.mH if cb else b)
    same(f, c(5, 5), c(5, 5))
    same(f, c(3, 6, 6), c(3, 6, 6))


def test_addmm_complex_scalars():
    same(lambda m, a, b: torch.addmm(m, a, b, beta=0.5 - 1j, alpha=2 + 0.25j), c(4, 6), c(4, 5), c(5, 6))


def test_conj_neg_views():
    same(lambda a: a.conj().contiguous(), c(4, 7))
    same(lambda a: a.conj().imag.clone(), c(4, 7))  # neg bit
    same(lambda a: a.t().conj()[1:, ::2] * 2, c(4, 7))
    d = torch.zeros(7, dtype=torch.complex64, device="webgpu")
    x = c(7)
    d.conj().copy_(x.to("webgpu"))
    assert torch.equal(d.cpu(), x.conj().resolve_conj())


def test_casts_and_parts():
    r = torch.randn(3, 5)
    same(lambda a: a.to(torch.complex64), r)
    same(lambda a, b: torch.complex(a, b), r, r + 1)
    same(lambda a, b: torch.polar(a, b), r.abs(), r)
    z = c(3, 5)
    same(torch.abs, z)
    same(torch.angle, z)
    same(lambda a, b: a * b, z, r)
    same(lambda a, b: a + b, r, z)
    same(lambda a: a * (1 - 2j) + 3j, z)


@pytest.mark.parametrize("dim", [None, 0, 1, (0, 2)])
def test_reductions(dim):
    z = c(3, 5, 4)
    same(lambda a: a.sum() if dim is None else a.sum(dim), z)
    same(lambda a: a.mean() if dim is None else a.mean(dim), z)
    same(lambda a: torch.linalg.vector_norm(a, dim=dim), z)


def test_abs_does_not_overflow():
    z = torch.tensor([3e30 + 4e30j, 3e-30 + 4e-30j, 0j], dtype=torch.complex64)
    torch.testing.assert_close(z.to("webgpu").abs().cpu(), z.abs(), rtol=1e-5, atol=0)


def test_rotary_embedding():
    """Llama-style complex RoPE, with gradients."""
    x = torch.randn(2, 6, 3, 8)
    ang = torch.outer(torch.arange(6.0), 1e4 ** (-torch.arange(0, 8, 2) / 8))

    def f(x, ang):
        x = x.requires_grad_()
        rot = torch.polar(torch.ones_like(ang), ang)[None, :, None]
        y = torch.view_as_real(torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2)) * rot).flatten(3)
        (y ** 3).sum().backward()
        return torch.cat([y.detach(), x.grad])
    torch.testing.assert_close(f(x.to("webgpu"), ang.to("webgpu")).cpu(), f(x.clone(), ang), atol=1e-4, rtol=1e-4)
