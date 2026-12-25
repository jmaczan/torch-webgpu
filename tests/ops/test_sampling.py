"""Distributions of random samples against the analytic moments / CDFs, and
ops composed from others."""

import math

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
N = 200_000


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(1234)


def close(sample, mean, var):
    """Mean and variance within 5 standard errors (roughly, for the variance)."""
    s = sample.double().cpu()
    n = s.numel()
    assert abs(s.mean().item() - mean) < 5 * math.sqrt(var / n)
    kurt = ((s - s.mean()) ** 4).mean().item() / s.var().item() ** 2
    assert abs(s.var().item() - var) < 5 * var * math.sqrt((kurt - 1) / n)


@pytest.mark.parametrize("alpha", [0.05, 0.5, 1.0, 3.7, 50.0, 1e4])
def test_gamma(alpha):
    s = torch._standard_gamma(torch.full((N,), alpha, device=D))
    assert (s > 0).all()
    close(s, alpha, alpha)
    # Kolmogorov-Smirnov against the regularized incomplete gamma function
    x = s.double().cpu().sort().values
    cdf = torch.special.gammainc(torch.full_like(x, alpha), x)
    # (samples below the smallest float are clamped to it)
    gap = (cdf - torch.arange(N, dtype=torch.float64) / N).abs()[x > 1.2e-38]
    assert gap.max() < 1.95 / math.sqrt(N)


@pytest.mark.parametrize("lam", [0.0, 0.01, 1.0, 9.9, 10.0, 47.5, 3000.0, 1e6])
def test_poisson(lam):
    s = torch.poisson(torch.full((N,), lam, device=D))
    if lam == 0:
        assert not s.any()
        return
    assert (s >= 0).all() and (s == s.round()).all()
    close(s, lam, lam)
    if lam < 100:
        k = torch.arange(0, int(lam + 12 * math.sqrt(lam) + 10), dtype=torch.float64)
        p = torch.exp(k * math.log(lam) - lam - torch.lgamma(k + 1))
        freq = torch.bincount(s.cpu().long(), minlength=len(k)).double()[: len(k)] / N
        assert ((freq - p).abs() < 5.5 * torch.sqrt(p / N) + 1e-4).all()


def test_dirichlet():
    a = torch.tensor([0.5, 2.0, 7.5], device=D)
    s = torch.distributions.Dirichlet(a).sample((50_000,))
    torch.testing.assert_close(s.sum(-1), torch.ones(50_000, device=D))
    torch.testing.assert_close(s.mean(0).cpu(), a.cpu() / 10, atol=0.01, rtol=0)


def test_normal_with_tensor_parameters():
    m, s = torch.tensor([[-3.0], [5.0]], device=D), torch.tensor([0.5, 2.0], device=D)
    x = torch.normal(m.expand(2, 2).repeat(N // 4, 1, 1), s)
    assert x.shape == (N // 4, 2, 2)
    torch.testing.assert_close(x.mean(0).cpu(), m.expand(2, 2).cpu(), atol=0.05, rtol=0)
    torch.testing.assert_close(x.std(0).cpu(), s.expand(2, 2).cpu(), atol=0.05, rtol=0)
    close(torch.normal(torch.full((N,), 2.0, device=D), 3.0), 2, 9)
    close(torch.normal(2.0, torch.full((N,), 3.0, device=D)), 2, 9)
    out = torch.empty(0, device=D)
    torch.normal(torch.zeros(5, device=D), torch.ones(5, device=D), out=out)
    assert out.shape == (5,)
    torch.normal(0.0, torch.tensor([-1.0], device=D))
    with pytest.raises(RuntimeError, match="invalid distribution"):
        torch.webgpu.synchronize()


@pytest.mark.parametrize("dt", [torch.int64, torch.int32, torch.float32])
def test_randperm(dt):
    p = torch.randperm(10_000, device=D, dtype=dt)
    assert p.dtype == dt and torch.equal(p.cpu().sort().values.long(), torch.arange(10_000))
    assert not torch.equal(p, torch.randperm(10_000, device=D, dtype=dt))
    assert torch.randperm(0, device=D).numel() == 0
    # every position is equally likely for the first element
    first = torch.stack([torch.randperm(4, device=D)[0] for _ in range(400)]).cpu()
    assert (torch.bincount(first, minlength=4) > 60).all()


def test_seed_reproduces():
    def draw():
        torch.manual_seed(7)
        a = torch.full((100,), 2.0, device=D)
        return torch.cat([torch._standard_gamma(a), torch.poisson(a), torch.normal(a, a), torch.randperm(100, device=D).float()])
    assert torch.equal(draw(), draw())


def test_rrelu():
    x = torch.randn(N, device=D, requires_grad=True)
    y = torch.nn.functional.rrelu(x, 0.1, 0.3, training=True)
    y.sum().backward()
    slope = (y / x)[x < 0]
    assert torch.equal(y[x > 0], x[x > 0]) and (slope > 0.0999).all() and (slope < 0.3001).all()
    close(slope.detach(), 0.2, 0.04 / 12)
    torch.testing.assert_close(x.grad[x < 0], slope.detach())
    assert (x.grad[x > 0] == 1).all()
    torch.nn.functional.rrelu_(y.detach().clone(), training=True)


def test_gamma_gradient():
    a = torch.logspace(-1.5, 3, 300)
    x = torch._standard_gamma(a)
    got, ref = torch._standard_gamma_grad(a.to(D), x.to(D)).cpu(), torch._standard_gamma_grad(a.double(), x.double()).float()
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=5e-3)


def test_shifts():
    a, b = torch.tensor([1, -8, 100], dtype=torch.int32), torch.tensor([3, 1, 2], dtype=torch.int32)
    for x, y in ((a, b), (a, 2)):
        dx, dy = x.to(D), y.to(D) if isinstance(y, torch.Tensor) else y
        torch.testing.assert_close((dx << dy).cpu(), x << y)
        torch.testing.assert_close((dx >> dy).cpu(), x >> y)
    dx = a.to(D)
    dx <<= 2
    dx >>= b.to(D)
    assert torch.equal(dx.cpu(), (a << 2) >> b)


def test_matrix_exp_accuracy():
    for scale in (0.3, 1, 3, 9):
        a = torch.empty(200, 5, 5).uniform_(-scale, scale)
        ref = torch.linalg.matrix_exp(a.double())
        err = (torch.linalg.matrix_exp(a.to(D)).cpu() - ref).abs() / ref.abs().amax((-1, -2), True)
        assert err.max() < 2e-6 * max(1, scale)


@pytest.mark.parametrize("scale", [1e-3, 0.1, 1.0, 5.0])
def test_matrix_exp(scale):
    # one batch mixes matrices that need different numbers of squarings
    a = torch.randn(3, 6, 6) * scale * torch.tensor([0.1, 0.5, 1.0]).view(3, 1, 1)
    da = a.to(D).requires_grad_()
    a.requires_grad_()
    y, dy = torch.linalg.matrix_exp(a), torch.linalg.matrix_exp(da)
    tol = 2e-4 * y.abs().max().item() + 1e-6
    torch.testing.assert_close(dy.detach().cpu(), y.detach(), atol=tol, rtol=0)
    y.sum().backward()
    dy.sum().backward()
    torch.testing.assert_close(da.grad.cpu(), a.grad, atol=1e-3 * a.grad.abs().max().item(), rtol=0)


@pytest.mark.parametrize("n,p", [(1, 0.3), (12, 0.4), (40, 0.05), (40, 0.95), (100, 0.5), (1000, 0.013), (5000, 0.77), (1e6, 1e-6), (1e6, 0.2)])
def test_binomial(n, p):
    s = torch.binomial(torch.full((N,), float(n), device=D), torch.full((N,), p, device=D))
    assert (s >= 0).all() and (s <= n).all() and (s == s.round()).all()
    close(s, n * p, n * p * (1 - p))
    if n <= 5000:  # chi-squared against the exact probabilities
        k = torch.arange(n + 1, dtype=torch.float64)
        lp = math.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)
        expect = lp.exp() * N
        seen = torch.bincount(s.long().cpu(), minlength=int(n) + 1).double()
        big = expect > 10
        chi = ((seen - expect)[big] ** 2 / expect[big]).sum().item()
        dof = max(int(big.sum()) - 1, 1)
        assert chi < dof + 5 * math.sqrt(2 * dof) + 10


def test_binomial_edges():
    c, p = torch.tensor([0.0, 5, 5, float("nan"), 5]), torch.tensor([0.5, 0, 1, 0.5, float("nan")])
    torch.testing.assert_close(torch.binomial(c.to(D), p.to(D)).cpu(), torch.tensor([0.0, 0, 5, float("nan"), float("nan")]), equal_nan=True)
    assert torch.binomial(c[1:2].to(D), torch.rand(3, 1, device=D)).shape == (3, 1)
