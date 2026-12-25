"""lstsq, pinv and matrix_rank against float64 on the CPU."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
DRIVERS = [None, "gels", "gelsy", "gelsd", "gelss"]


def close(a, b, tol=2e-5):
    assert a.shape == b.shape and (a.cpu().double() - b.double()).norm() <= tol * b.double().norm() + 1e-300, (a.shape, b.shape)


@pytest.mark.parametrize("driver", DRIVERS)
@pytest.mark.parametrize("a,b", [((5, 3), (5, 2)), ((5, 3), (5,)), ((2, 5, 3), (2, 5)), ((2, 5, 3), (2, 5, 4)), ((3, 5), (3, 2)), ((1, 5, 3), (4, 5, 2)),
                                 ((2, 1, 7, 4), (1, 3, 7, 2)), ((3, 3), (3, 2)), ((100, 20), (100, 3)), ((4, 12, 30), (4, 12, 1))])
def test_lstsq(a, b, driver):
    a, b = torch.randn(a), torch.randn(b)
    r, e = torch.linalg.lstsq(a.to(D), b.to(D), driver=driver), torch.linalg.lstsq(a.double(), b.double(), driver=driver)
    close(r.solution, e.solution, 1e-4)
    close(r.residuals, e.residuals, 1e-4)
    close(r.singular_values, e.singular_values)
    assert torch.equal(r.rank.cpu(), e.rank) and r.rank.dtype == torch.int64


@pytest.mark.parametrize("m,n", [(300, 80), (80, 300), (100, 100)])
@pytest.mark.parametrize("driver", [None, "gels"])
def test_lstsq_larger(m, n, driver):
    # (well conditioned)
    a, b = torch.randn(8, m, n) + 20 * torch.eye(m, n), torch.randn(8, m, 2)
    r, e = torch.linalg.lstsq(a.to(D), b.to(D), driver=driver), torch.linalg.lstsq(a.double(), b.double(), driver=driver)
    close(r.solution, e.solution)
    close(r.residuals, e.residuals)
    assert torch.equal(r.rank.cpu(), e.rank)


@pytest.mark.parametrize("driver", ["gelsy", "gelsd", "gelss"])
def test_lstsq_rank_deficient(driver):
    a, b = torch.randn(3, 12, 2) @ torch.randn(3, 2, 6), torch.randn(3, 12, 2)
    r = torch.linalg.lstsq(a.to(D), b.to(D), driver=driver)
    assert r.rank.tolist() == [2, 2, 2] and r.residuals.numel() == 0
    close(r.solution, torch.linalg.pinv(a.double(), rtol=1e-5) @ b.double(), 1e-4)
    z = torch.linalg.lstsq(torch.zeros(5, 3, device=D), b[0, :5].to(D), driver=driver)
    assert z.rank.item() == 0 and not z.solution.any()


def test_lstsq_errors():
    a = torch.randn(6, 4)
    a[:, 2] = 0
    with pytest.raises(torch.linalg.LinAlgError, match="error code: 3"):
        torch.linalg.lstsq(a.to(D), torch.ones(6, 1, device=D), driver="gels")


def test_lstsq_grad():
    a, b = torch.randn(3, 7, 4), torch.randn(3, 7, 2)
    g = []
    for x, y in ((a.to(D), b.to(D)), (a.double(), b.double())):
        x, y = x.requires_grad_(), y.requires_grad_()
        torch.linalg.lstsq(x, y).solution.pow(2).sum().backward()
        g.append((x.grad, y.grad))
    close(g[0][0], g[1][0], 1e-3)
    close(g[0][1], g[1][1], 1e-3)


@pytest.mark.parametrize("kw", [{}, {"rtol": 0.3}, {"atol": 1.0}, {"atol": 0.0}, {"atol": 0.5, "rtol": 0.2}, {"hermitian": True}, {"hermitian": True, "rtol": 0.4}])
@pytest.mark.parametrize("shape", [(5, 5), (2, 6, 6), (3, 1, 8, 8)])
def test_pinv_and_rank(shape, kw):
    a = torch.randn(shape)
    a = a + a.mT
    a[..., 0, :] = 0
    a[..., :, 0] = 0
    close(torch.linalg.pinv(a.to(D), **kw), torch.linalg.pinv(a.double(), **({"rtol": 1e-6} | kw if "atol" not in kw or not kw["atol"] else kw)), 1e-4)
    assert torch.equal(torch.linalg.matrix_rank(a.to(D), **kw).cpu(), torch.linalg.matrix_rank(a, **kw))
    if "atol" in kw:
        t = torch.full(shape[:-2], kw["atol"])
        assert torch.equal(torch.linalg.matrix_rank(a.to(D), atol=t.to(D)).cpu(), torch.linalg.matrix_rank(a, atol=t))


def test_pinv_shapes_and_grad():
    a = torch.randn(2, 9, 4)
    close(torch.linalg.pinv(a.to(D)), torch.linalg.pinv(a.double()))
    close(torch.linalg.pinv(a.mT.to(D)), torch.linalg.pinv(a.mT.double()))
    assert torch.linalg.matrix_rank(a.to(D), 1e-3).tolist() == [4, 4]
    x, y = a.to(D).requires_grad_(), a.double().requires_grad_()
    torch.linalg.pinv(x).pow(2).sum().backward()
    torch.linalg.pinv(y).pow(2).sum().backward()
    close(x.grad, y.grad, 1e-4)
