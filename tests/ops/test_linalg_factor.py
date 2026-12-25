"""Cholesky, LU, triangular solves and their users, checked by residuals
(sizes around the 32-column block and beyond one recursion level)."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
SIZES = [1, 2, 5, 31, 32, 33, 64, 100, 200, 513]


C = torch.complex64
DTYPES = pytest.mark.parametrize("dt", [torch.float32, C])


def double(a):
    return a.to(torch.complex128 if a.is_complex() else torch.float64)


def rel(a, b):
    return ((double(a.cpu()) - double(b)).norm() / (double(b).norm() + 1e-30)).item()


def spd(*batch, n, dt=torch.float32):
    a = torch.randn(*batch, n, n, dtype=dt)
    return a @ a.mH + n * torch.eye(n)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("upper", [False, True])
@DTYPES
def test_cholesky(n, upper, dt):
    a = spd(3, n=n, dt=dt)
    # Only one triangle may be read.
    junk = (a.triu() if upper else a.tril()) + (torch.full_like(a, 7.0).tril(-1) if upper else torch.full_like(a, 7.0).triu(1))
    f, info = torch.linalg.cholesky_ex(junk.to(D), upper=upper)
    assert info.cpu().tolist() == [0, 0, 0]
    f = f.cpu()
    assert torch.equal(f, f.triu() if upper else f.tril())
    assert rel(f.mH @ f if upper else f @ f.mH, a) < 2e-6
    b = torch.randn(3, n, 4, dtype=dt)
    assert rel(a @ torch.cholesky_solve(b.to(D), f.to(D), upper=upper).cpu(), b) < 2e-5
    assert rel(a @ torch.cholesky_inverse(f.to(D), upper=upper).cpu(), torch.eye(n, dtype=dt).expand(3, n, n)) < 2e-5


def test_cholesky_failure():
    a = torch.stack([torch.eye(80) for _ in range(3)])
    a[1, 40, 40] = -1
    a[2, 3, 3] = 0
    _, info = torch.linalg.cholesky_ex(a.to(D))
    assert info.cpu().tolist() == [0, 41, 4]
    with pytest.raises(torch.linalg.LinAlgError):
        torch.linalg.cholesky(a.to(D))


@pytest.mark.parametrize("m,n", [(s, s) for s in SIZES] + [(100, 40), (40, 100), (33, 1), (1, 33), (70, 32)])
@DTYPES
def test_lu(m, n, dt):
    a = torch.randn(2, m, n, dtype=dt)
    lu, piv, info = torch.linalg.lu_factor_ex(a.to(D))
    p, l, u = torch.lu_unpack(lu, piv)
    assert rel(double(p.cpu()) @ double(l.cpu()) @ double(u.cpu()), a) < (5e-6 if dt.is_complex else 3e-6)
    assert l.abs().max().item() <= (2**0.5 if dt.is_complex else 1.0) + 1e-6  # partial pivoting
    assert info.cpu().tolist() == [0, 0]
    if max(m, n) <= 100:
        assert torch.equal(piv.cpu(), torch.linalg.lu_factor_ex(a)[1])
    p, l, u = torch.linalg.lu(a.to(D))
    assert rel(double(p.cpu()) @ double(l.cpu()) @ double(u.cpu()), a) < (5e-6 if dt.is_complex else 3e-6)


@pytest.mark.parametrize("n", SIZES)
@DTYPES
def test_solve_inv_det(n, dt):
    torch.manual_seed(n)
    a = torch.randn(2, n, n, dtype=dt) + 3 * n**0.5 * torch.eye(n).flip(0)  # needs row swaps
    d = a.to(D)
    b = torch.randn(2, n, 3, dtype=dt)
    assert rel(a @ torch.linalg.solve(d, b.to(D)).cpu(), b) < 2e-5
    assert rel(torch.linalg.solve(d, b.mT.to(D), left=False).cpu() @ a, b.mT) < 2e-5
    assert rel(a @ torch.linalg.solve(d, b[..., 0].to(D)).cpu()[..., None], b[..., :1]) < 2e-5
    assert rel(a @ torch.linalg.inv(d).cpu(), torch.eye(n, dtype=dt).expand(2, n, n)) < 2e-5
    lu, piv = torch.linalg.lu_factor(d)
    assert rel(a.mH @ torch.linalg.lu_solve(lu, piv, b.to(D), adjoint=True).cpu(), b) < 2e-5
    assert rel(torch.linalg.lu_solve(lu, piv, b.mT.to(D), left=False, adjoint=True).cpu() @ a.mH, b.mT) < 2e-5
    s, ld = torch.linalg.slogdet(double(a))
    sd, ldd = torch.linalg.slogdet(d)
    assert rel(sd, s) < (1e-4 if dt.is_complex else 1e-30)
    torch.testing.assert_close(ldd.cpu().double(), ld, rtol=1e-5, atol=1e-4)
    if n <= 33:
        scale = 3 * n**0.5
        torch.testing.assert_close(torch.linalg.det(d / scale).cpu(), torch.linalg.det(double(a) / scale).to(dt), rtol=1e-4, atol=1e-5)


def test_singular():
    a = torch.eye(50).repeat(2, 1, 1)
    a[1, :, 34] = 0
    assert torch.linalg.lu_factor_ex(a.to(D))[2].cpu().tolist() == [0, 35]
    assert torch.linalg.det(a.to(D)).cpu().tolist() == [1.0, 0.0]
    with pytest.raises(torch.linalg.LinAlgError):
        torch.linalg.inv(a.to(D))


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("unit", [False, True])
@DTYPES
def test_solve_triangular(upper, left, unit, dt):
    for n in (3, 32, 90):
        t = torch.randn(n, n, dtype=dt) / n + 2 * torch.eye(n)
        ref = t.triu() if upper else t.tril()
        if unit:
            ref = ref - ref.diag().diag() + torch.eye(n)
        b = torch.randn(4, n, 7, dtype=dt) if left else torch.randn(4, 7, n, dtype=dt)  # t is broadcast
        x = torch.linalg.solve_triangular(t.to(D), b.to(D), upper=upper, left=left, unitriangular=unit).cpu()
        assert rel(ref @ x if left else x @ ref, b) < 1e-5


def test_many_small_matrices():
    a = spd(5000, n=6)
    assert rel(a @ torch.linalg.inv(a.to(D)).cpu(), torch.eye(6).expand_as(a)) < 1e-5
    f = torch.linalg.cholesky(a.to(D)).cpu()
    assert rel(f @ f.mT, a) < 1e-6


@pytest.mark.parametrize("f", [lambda a: torch.linalg.inv(a).square().sum(), lambda a: torch.linalg.slogdet(a)[1].sum(),
                               lambda a: torch.linalg.det(a / 10).sum(), lambda a: torch.linalg.cholesky(a @ a.mH).sum(),
                               lambda a: torch.linalg.solve(a, a.square()).square().sum()])
@DTYPES
def test_grads(f, dt):
    torch.manual_seed(0)
    a = torch.randn(2, 12, 12, dtype=dt) + 6 * torch.eye(12)
    x, y = a.to(D).requires_grad_(), double(a).requires_grad_()
    f(x).abs().backward()
    f(y).abs().backward()
    assert rel(x.grad, y.grad) < 1e-4


def test_complex_spectral_filters():
    """Many small complex systems, as in beamforming."""
    a, b = spd(2, 257, n=6, dt=C), torch.randn(2, 257, 6, 1, dtype=C)
    same = torch.linalg.solve(double(a), double(b))
    assert rel(torch.linalg.solve(a.to(D), b.to(D)), same) < 1e-5
    assert rel(torch.cholesky_solve(b.to(D), torch.linalg.cholesky(a.to(D))), same) < 1e-5
    assert rel(torch.linalg.matrix_exp(a.to(D) / 20), torch.linalg.matrix_exp(double(a) / 20)) < 1e-5
