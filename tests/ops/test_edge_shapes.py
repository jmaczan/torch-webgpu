"""Shapes and aliasing that real models produce but op databases rarely test."""

import copy

import pytest
import torch
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"


def test_matmul_over_an_empty_dimension():
    """A mixture-of-experts expert that gets no tokens."""
    a, b = torch.randn(6, 4, device=D), torch.randn(4, 3, device=D)
    assert torch.equal((a[:, 4:] @ b[4:]).cpu(), torch.zeros(6, 3))
    assert torch.equal((a[None, :, 4:] @ b[None, 4:]).cpu(), torch.zeros(1, 6, 3))
    m = torch.randn(6, 3, device=D)
    torch.testing.assert_close(torch.addmm(m, a[:, 4:], b[4:], beta=2).cpu(), 2 * m.cpu())
    assert (a[6:] @ b).shape == (0, 3)


def test_matmul_into_another_slice():
    b = torch.randn(4, 3, 5, 5)
    d = b.to(D)
    torch.matmul(d[0], d[1], out=d[2])
    torch.testing.assert_close(d[2].cpu(), b[0] @ b[1])
    assert torch.equal(d[3].cpu(), b[3]) and torch.equal(d[0].cpu(), b[0])


def test_copy_within_one_buffer():
    x = torch.arange(40.0)
    d = x.to(D)
    d[:10].copy_(d[20:30])
    x[:10].copy_(x[20:30])
    assert torch.equal(d.cpu(), x)


@pytest.mark.parametrize("nd", [1, 2, 3])
def test_circular_padding(nd):
    x = torch.randn(2, 3, *[5, 6, 7][:nd])
    pad = (2, 1) * nd
    assert torch.equal(F.pad(x.to(D), pad, mode="circular").cpu(), F.pad(x, pad, mode="circular"))


@pytest.mark.parametrize("move_first", [True, False])
def test_lazy_modules(move_first):
    m = torch.nn.Sequential(torch.nn.LazyConv2d(4, 3), torch.nn.LazyBatchNorm2d(), torch.nn.Flatten(), torch.nn.LazyLinear(5))
    x = torch.randn(2, 3, 6, 6)
    if not move_first:
        m(x)
    m = m.to(D)
    y = m(x.to(D))
    assert all(p.device.type == D for p in m.parameters())
    y.sum().backward()
    ref = copy.deepcopy(m).cpu().train()
    torch.testing.assert_close(y.detach().cpu(), ref(x).detach(), atol=1e-5, rtol=1e-4)
