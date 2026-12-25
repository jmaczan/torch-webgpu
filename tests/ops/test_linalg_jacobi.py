"""eigh and SVD of small matrices: by reconstruction, orthogonality and
float64 reference values (the signs of the vectors are arbitrary)."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
NAMED = {
    "zeros": torch.zeros(3, 12, 12), "tiny_zeros": torch.zeros(2, 3, 3), "eye": torch.eye(32), "ones": torch.ones(2, 32, 32),
    "minus_ones": -torch.ones(2, 20, 20), "diag": torch.diag(torch.tensor([3.0, -3.0, 1e-3, 0.0, 3.0])),
    "large": 1e30 * torch.eye(16).roll(1, 0) + 3e29, "small": 1e-30 * torch.eye(16).roll(1, 0) + 3e-31,
}


def norms(a):
    return a.double().norm(dim=(-2, -1)).clamp_min(1e-300)


def orthonormal(q, tol):
    assert (q.mT @ q - torch.eye(q.shape[-1], dtype=torch.float64)).abs().max() < tol


def check_eigh(a, uplo="L"):
    w, v = torch.linalg.eigh(a.to(D), UPLO=uplo)
    w, v = w.cpu().double(), v.cpu().double()
    ref = torch.linalg.eigvalsh(a.double(), UPLO=uplo)
    t = a.double().tril() + a.double().tril(-1).mT if uplo == "L" else a.double().triu() + a.double().triu(1).mT
    orthonormal(v, 2e-6)
    assert (norms(v * w.unsqueeze(-2) @ v.mT - t) < 4e-6 * norms(t) + 1e-299).all()
    assert ((w - ref).abs().amax(-1) < 1e-6 * norms(t) + 1e-299).all()
    assert (w.diff(dim=-1) >= 0).all()


def check_svd(a, full=False):
    u, s, vh = (t.cpu().double() for t in torch.linalg.svd(a.to(D), full_matrices=full))
    k = min(a.shape[-2:])
    assert u.shape == (*a.shape[:-1], a.shape[-2] if full else k) and vh.shape == (*a.shape[:-2], a.shape[-1] if full else k, a.shape[-1])
    orthonormal(u, 4e-6)
    orthonormal(vh.mT, 4e-6)
    assert (norms(u[..., :k] * s.unsqueeze(-2) @ vh[..., :k, :] - a.double()) < 3e-6 * norms(a) + 1e-299).all()
    assert ((s - torch.linalg.svdvals(a.double())).abs().amax(-1) < 1e-6 * norms(a) + 1e-299).all()
    assert (s.diff(dim=-1) <= 0).all() and (s >= 0).all()


@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 9, 17, 32, 45, 60])
def test_eigh(n):
    a = torch.randn(17, n, n)
    check_eigh(a)
    check_eigh(a, "U")
    w = torch.linalg.eigvalsh(a.to(D)).cpu()
    assert torch.allclose(w.double(), torch.linalg.eigvalsh(a.double()), atol=2e-5)
    check_eigh(a[:, :, :].mT.reshape(17, 1, n, n))


@pytest.mark.parametrize("m,n", [(1, 1), (3, 3), (8, 8), (16, 8), (17, 8), (9, 9), (32, 32), (40, 32), (32, 40), (64, 30), (500, 20), (7, 31), (1, 9), (9, 1), (44, 44)])
def test_svd(m, n):
    a = torch.randn(17, m, n)
    check_svd(a)
    check_svd(a, full=True)
    check_svd(a[0]) if min(m, n) <= 32 else None
    s = torch.linalg.svdvals(a.to(D)).cpu()
    assert torch.allclose(s.double(), torch.linalg.svdvals(a.double()), atol=2e-5)


@pytest.mark.parametrize("name", NAMED)
def test_special_matrices(name):
    a = NAMED[name]
    check_eigh(a)
    check_svd(a)


def test_degenerate():
    low = torch.randn(8, 30, 4)
    check_svd(low @ torch.randn(8, 4, 30))
    check_svd(low @ torch.randn(8, 4, 12), full=True)
    check_eigh(low @ low.mT)
    q = torch.linalg.qr(torch.randn(8, 20, 20))[0]
    check_eigh(q @ torch.diag(torch.tensor([1.0] * 10 + [-1.0] * 10)) @ q.mT)
    check_svd(q)
    check_svd(torch.randn(4, 20, 20) * torch.logspace(0, -12, 20))
    r = torch.randn(4, 10, 10)
    r[:, :, 3] = 0
    r[:, 5] = 0
    check_svd(r)


def test_many_and_memory_layouts():
    a = torch.randn(70000, 3, 3)
    check_eigh(a)
    check_svd(a)
    b = torch.randn(4, 6, 5, 3)
    x = b.to(D).permute(1, 2, 0, 3)[1:, :, :, ::2]
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    assert torch.allclose((u * s.unsqueeze(-2) @ vh).cpu(), b.permute(1, 2, 0, 3)[1:, :, :, ::2], atol=1e-5)
    w, v = torch.empty(0, device=D), torch.empty(0, device=D)
    torch.linalg.eigh(a[:5].to(D), out=(w, v))
    assert w.shape == (5, 3) and v.shape == (5, 3, 3)


@pytest.mark.parametrize("f", [torch.linalg.eigh, torch.linalg.svd])
def test_not_finite(f):
    a = torch.eye(4).repeat(3, 1, 1)
    a[1, 2, 1] = float("nan")
    with pytest.raises(torch.linalg.LinAlgError):
        f(a.to(D))
    a[1, 2, 1] = float("inf")
    with pytest.raises(torch.linalg.LinAlgError):
        f(a.to(D))


@pytest.mark.parametrize("f", [
    lambda x: torch.linalg.eigvalsh(x).pow(3).sum(),
    lambda x: (torch.linalg.eigh(x)[1].abs() * torch.arange(6.0, device=x.device)).sum(),
    lambda x: torch.linalg.svdvals(x).log().sum(),
    lambda x: (lambda u, s, vh: (u @ vh).pow(3).sum() + s.pow(2).sum())(*torch.linalg.svd(x[:, :, :4], full_matrices=False)),
    lambda x: torch.linalg.matrix_norm(x, 2).sum() + torch.linalg.matrix_norm(x, "nuc").sum(),
])
def test_grads(f):
    a = torch.randn(3, 6, 6) + torch.diag(torch.arange(6.0) * 3)
    a = a + a.mT
    x, y = a.to(D).requires_grad_(), a.double().requires_grad_()
    f(x).backward()
    f(y).backward()
    assert (x.grad.cpu() - y.grad).norm() < 1e-4 * y.grad.norm()
