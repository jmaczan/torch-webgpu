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


@pytest.mark.parametrize("kw", [{"kernel_size": 1000, "ceil_mode": True}, {"kernel_size": (5, 3), "stride": (2, 3), "padding": (2, 1)},
                                {"kernel_size": 3, "stride": 2, "padding": 1, "count_include_pad": False, "ceil_mode": True},
                                {"kernel_size": 2, "stride": 3, "divisor_override": 7}])
def test_avg_pool_gradient(kw):
    """EfficientNet pools 8 x 8 maps with a kernel of its channel count."""
    x = torch.randn(2, 3, 8, 11)
    grads = []
    for dev in ("cpu", D):
        a = x.to(dev).detach().requires_grad_()
        y = F.avg_pool2d(a, **kw)
        (y * torch.arange(y.numel(), device=dev).view(y.shape).cos()).sum().backward()
        grads.append(a.grad.cpu())
    torch.testing.assert_close(grads[1], grads[0])


def test_avg_pool_gradient_keeps_nan_local():
    g = torch.ones(1, 1, 4, 4, device=D)
    g[0, 0, 0, 0] = float("nan")
    x = torch.ones(1, 1, 8, 8, device=D, requires_grad=True)
    F.avg_pool2d(x, 2).backward(g)
    assert x.grad.isnan().sum() == 4 and x.grad[0, 0, :2, :2].isnan().all()


def test_input_gradient_of_a_large_image():
    """No patch buffer (2.5 GB here) for the first convolution of a ResNet."""
    x = torch.randn(1, 3, 448, 448, device=D, requires_grad=True)
    before = torch.webgpu.max_memory_allocated()
    F.conv2d(x, torch.randn(64, 3, 7, 7, device=D), stride=2, padding=3).sum().backward()
    assert x.grad.isfinite().all() and torch.webgpu.max_memory_allocated() < max(before, 200 << 20)


@pytest.mark.parametrize("kw", [{"stride": 2, "padding": 1, "output_padding": 1}, {"stride": 3, "dilation": 2, "groups": 2}, {"stride": 1, "dilation": 3, "output_padding": 2}, {"padding": 4}])
def test_transposed_convolution(kw):
    g = kw.get("groups", 1)
    x, w, b = torch.randn(2, 6, 9, 7), torch.randn(6, 4 // g * 2, 4, 3), torch.randn(4 // g * 2 * g)
    if "padding" in kw and kw["padding"] == 4:
        w = torch.randn(6, 8, 9, 9)
    res = []
    for dev in ("cpu", D):
        a = [t.to(dev).detach().requires_grad_() for t in (x, w, b)]
        y = F.conv_transpose2d(*a, **kw)
        (y * torch.arange(y.numel(), device=dev).view(y.shape).cos()).sum().backward()
        res.append([y.detach().cpu()] + [t.grad.cpu() for t in a])
    for p, q in zip(*res):
        torch.testing.assert_close(q, p, atol=1e-4, rtol=1e-4)
