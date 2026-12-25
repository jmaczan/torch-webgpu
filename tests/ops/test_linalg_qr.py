"""QR and Householder products, checked by reconstruction, orthogonality and
float64 reference values."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"


def close(a, b, tol, scale=None):
    a, b = a.cpu().double(), b.double()
    scale = b.norm().item() if scale is None else scale
    err = (a - b).norm().item() / (scale + 1e-300)
    assert err < tol, err


def orthonormal(q, tol=1e-5):
    q = q.cpu().double()
    eye = torch.eye(q.shape[-1], dtype=torch.float64).expand(*q.shape[:-2], -1, -1)
    assert (q.mT @ q - eye).abs().max() < tol


SHAPES = [(1, 1), (5, 5), (16, 16), (17, 17), (64, 64), (100, 100), (300, 20), (20, 50), (130, 129), (1, 7), (7, 1), (700, 40)]


@pytest.mark.parametrize("m,n", SHAPES)
def test_qr(m, n):
    a = torch.randn(2, m, n)
    for mode in ("reduced", "complete"):
        q, r = torch.linalg.qr(a.to(D), mode=mode)
        close(q.cpu() @ r.cpu(), a, 3e-6)
        orthonormal(q)
        assert torch.equal(r.cpu(), r.cpu().triu())
        qc, rc = torch.linalg.qr(a.double(), mode=mode)  # same signs as LAPACK
        close(r, rc, 1e-5)
    close(torch.linalg.qr(a.to(D), mode="r")[1], torch.linalg.qr(a.double(), mode="r")[1], 1e-5)
    h, tau = torch.geqrf(a.to(D))
    hc, tauc = torch.geqrf(a.double())
    close(tau, tauc, 1e-4)
    c = torch.randn(2, m, 3)
    for t in (False, True):
        close(torch.ormqr(h, tau, c.to(D), transpose=t), torch.ormqr(hc, tauc, c.double(), transpose=t), 1e-5)
        close(torch.ormqr(h, tau, c.mT.to(D), left=False, transpose=t), torch.ormqr(hc, tauc, c.mT.double(), left=False, transpose=t), 1e-5)


def test_qr_rank_deficient_and_scaled():
    r = torch.randn(40, 5) @ torch.randn(5, 30)
    for a in (r, torch.zeros(6, 4), torch.eye(20), torch.randn(20, 20) * 1e25, torch.randn(20, 20) * 1e-25):
        q, t = torch.linalg.qr(a.to(D))
        close(q.cpu().double() @ t.cpu().double(), a, 5e-6)
        orthonormal(q)


def test_qr_grad():
    a = torch.randn(2, 6, 6)

    def f(x):
        q, r = torch.linalg.qr(x)
        return q.pow(3).sum() + r.pow(2).sum()
    x, y = a.to(D).requires_grad_(), a.double().requires_grad_()
    f(x).backward()
    f(y).backward()
    close(x.grad, y.grad, 1e-3)
