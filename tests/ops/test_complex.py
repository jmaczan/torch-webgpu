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


@pytest.mark.parametrize("n", [1, 7, 300, 20000])
def test_scans(n):
    same(lambda a: a.cumsum(-1), c(2, n), tol=1e-3)
    same(lambda a: a.cumsum(0), c(3, 5))
    same(lambda a: a.cumprod(-1), torch.polar(torch.ones(2, n), torch.randn(2, n)), tol=1e-3)
    same(lambda a: a.cumprod(1), c(2, 9, 4))
    same(lambda a: a.clone().cumprod_(0).conj().cumsum_(0), c(5, 3))
    same(lambda a: a.cumsum(0), c(4)[1])


def test_scatter_and_index_add():
    x, s = c(6, 4), c(3, 4)
    i, j = torch.tensor([[0, 5, 5, 1], [2, 5, 0, 1], [0, 0, 3, 3]]), torch.tensor([4, 0, 4])
    same(lambda x, i, s: x.scatter_add(0, i, s), x, i, s)
    same(lambda x, i, s: x.clone().scatter_(0, i, s.conj(), reduce="add"), x, i, s)
    same(lambda x, i: x.scatter(0, i, 1 - 2j, reduce="add"), x, i)
    same(lambda x, j, s: x.index_add(0, j, s, alpha=2 - 1j), x, j, s)
    same(lambda x, j, s: x.mT.index_add_(1, j, s.mT), x, j, s)
    same(lambda x, j, s: x.index_put((j, j.clamp(max=3)), s[0, :3], accumulate=True), x, j, s)
    same(lambda x, j, s: x.clone().index_put_((j,), s.conj(), accumulate=True), x, j, s)
    same(lambda x, j, s: x.index_put((torch.arange(6, device=x.device)[:, None], j.clamp(max=3)), s[0, 0], accumulate=True), x, j, s)
    same(lambda x, j, s: x[1, 1].clone().index_add(0, j[1:2], s[0, 0]), x, j, s)


def test_logic_and_statistics():
    z = c(4, 5, 3)
    z[1, 2] = 0
    z[0, 0, 0] = 1j
    nan = z.clone()
    nan[3, 1, 1] = complex(0, float("nan"))
    for f in (torch.all, torch.any, lambda a: a.all(1), lambda a: a.any(2), torch.nonzero, torch.count_nonzero, lambda a: a.count_nonzero(0),
              torch.logical_not, lambda a: torch.logical_and(a, a.flip(0)), lambda a: torch.logical_or(a, a.real > 0), lambda a: torch.logical_xor(a, a.flip(1))):
        same(f, z)
        same(f, nan)
    for f in (torch.var, torch.std, torch.var_mean, torch.std_mean):
        for kw in ({}, {"dim": 1}, {"dim": (0, 2), "correction": 0, "keepdim": True}):
            for x, e in zip(*[r if isinstance(r, tuple) else (r,) for r in (f(z.to("webgpu"), **kw), f(z, **kw))]):
                torch.testing.assert_close(x.cpu(), e)
    d = z.to("webgpu")
    assert torch.equal(d, d.clone()) and not torch.equal(d, d + 1j) and not torch.equal(d, d[:2])
    same(torch.sinc, z)
    same(torch.nn.functional.silu, z)


def test_istft():
    x = torch.randn(2, 400)
    w = torch.hann_window(64)

    def f(x, w):
        s = torch.stft(x, 64, 16, window=w, return_complex=True)
        return torch.istft(s * (1 + 0.5j), 64, 16, window=w, length=400), torch.istft(s, 64, 16, window=w, length=400, return_complex=False)
    for a, b in zip(f(x.to("webgpu"), w.to("webgpu")), f(x, w)):
        torch.testing.assert_close(a.cpu(), b, atol=1e-4, rtol=1e-4)
    same(lambda x: torch.istft(x, 64, 16, window=torch.hann_window(64, device=x.device), onesided=False, return_complex=True), c(2, 64, 26))
