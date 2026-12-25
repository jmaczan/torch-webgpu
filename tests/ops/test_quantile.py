"""quantile and nanquantile without float64 ranks."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
MODES = ["linear", "lower", "higher", "midpoint", "nearest"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("f", [torch.quantile, torch.nanquantile])
def test_matches_cpu(f, mode):
    a = torch.randn(4, 9, 5)
    a[0, 3, 2] = a[1, :, 1] = float("nan")
    q = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.625, 0.9, 1.0])
    for x in (a, a.nan_to_num(0), torch.tensor(3.0)):
        for dim in (None, 0, 1, -1) if x.dim() else (None, 0):
            for keepdim in (False, True):
                for p in (q, q[3], 0.3, 0.5):
                    e = f(x, p, dim=dim, keepdim=keepdim, interpolation=mode)
                    r = f(x.to(D), p.to(D) if isinstance(p, torch.Tensor) else p, dim=dim, keepdim=keepdim, interpolation=mode)
                    torch.testing.assert_close(r.cpu(), e, equal_nan=True)


@pytest.mark.parametrize("n", [100_003, 5_000_001])
def test_exact_ranks(n):
    # float32 ranks would be off by a fraction of an element.
    a = torch.arange(n, dtype=torch.float32)[torch.randperm(n)]
    q = torch.tensor([0.123456, 0.3, 0.75, 0.999999])
    for mode in MODES:
        assert torch.equal(torch.quantile(a.to(D), q.to(D), interpolation=mode).cpu(), torch.quantile(a.double(), q.double(), interpolation=mode).float())


@pytest.mark.parametrize("mode", MODES)
def test_grad(mode):
    a = torch.randn(3, 8)
    a[1, 2] = float("nan")
    g = []
    for x, q in ((a.to(D), torch.tensor([0.3, 0.8], device=D)), (a.clone(), torch.tensor([0.3, 0.8]))):
        x, q = x.requires_grad_(), q.requires_grad_()
        torch.nanquantile(x, q, dim=1, interpolation=mode).pow(2).sum().backward()
        g.append((x.grad.cpu(), q.grad.cpu() if q.grad is not None else torch.zeros(2)))
    torch.testing.assert_close(g[0], g[1])


def test_errors():
    with pytest.raises(RuntimeError, match="non-empty"):
        torch.quantile(torch.empty(0, device=D), 0.5)
    with pytest.raises(RuntimeError, match="range"):
        torch.quantile(torch.ones(3, device=D), 1.5)
    with pytest.raises(RuntimeError, match="interpolation"):
        torch.quantile(torch.ones(3, device=D), 0.5, interpolation="x")
