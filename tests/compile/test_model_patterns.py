"""Graph patterns from real models that broke the compiler
(found with scripts/model_survey.py --compile)."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

D = "webgpu"


def check(f, *args, tol=1e-6):
    ref = f(*args)
    out = torch.compile(f)(*(a.to(D) for a in args)).cpu()
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_masking_with_a_large_constant():
    """OpenAI GPT's attention mask: the driver regrouped x + -1e4 - max(x)."""
    w, b = torch.randn(4, 64, 64), torch.tril(torch.ones(64, 64))
    check(lambda w, b: F.softmax(w * b + -1e4 * (1 - b), -1), w, b)


def test_many_inputs_in_one_kernel():
    """CANINE concatenates eight embedding lookups: sixteen inputs."""
    tables = torch.randn(12, 50, 4)
    ids = torch.randint(0, 50, (12, 6))
    check(lambda t, i: torch.cat([F.embedding(a, w) for a, w in zip(i.unbind(), t.unbind())], -1), tables, ids)

    class M(nn.Module):
        def __init__(self, combine):
            super().__init__()
            self.combine = combine
            self.e = nn.ModuleList(nn.Embedding(50, 4) for _ in range(12))

        def forward(self, *ids):
            return self.combine([e(i) for e, i in zip(self.e, ids)])

    for combine in (lambda x: torch.cat(x[:8], -1), lambda x: torch.cat(x, -1), sum):
        m = M(combine)
        xs = [torch.randint(0, 50, (3, 6)) for _ in range(12)]
        ref = m(*xs).detach()
        out = torch.compile(m.to(D))(*(x.to(D) for x in xs))
        torch.testing.assert_close(out.detach().cpu(), ref)


def test_cpu_float64_scalar_input():
    s = torch.tensor(0.1, dtype=torch.float64)
    x = torch.randn(8, 5)
    out = torch.compile(lambda x, s: (x * s).relu() + 1)(x.to(D), s)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.cpu(), (x * s).relu() + 1)


def test_clamped_position_lookup():
    """ProphetNet: positions cumsum(mask) clamped, then an embedding lookup."""
    table = torch.randn(128, 32)

    def f(mask, table):
        pos = (torch.cumsum(mask, 1) * mask).long() + 1
        return F.embedding(pos.clamp(0, 127), table) + F.embedding((torch.arange(9, device=mask.device) + 1).clamp(0, 127), table)
    check(f, torch.ones(2, 9, dtype=torch.long), table)


def test_kernel_without_tensors():
    """A kernel that only checks an index binds nothing but the error flag."""
    k = torch.webgpu  # keep the device initialised
    k.synchronize()
    from torch_webgpu._inductor.runtime import WGSLKernelRunner
    r = WGSLKernelRunner("empty", "//@BUFFERS@\n@compute @workgroup_size(1)\nfn main() { if (P.k.x == 0u) { atomicStore(&err_flag[0], 1u); } }\n",
                         [], 0, 1, True)
    r([], [], 1)
    k.synchronize()


@pytest.mark.parametrize("f", [lambda x, c: c.exp() * x + 1, lambda x, c: (c.exp() * x).max(-1)[0].topk(2, dim=1)[0], lambda x, c: x / c.sqrt()])
def test_cpu_scalar_tensors(f):
    """A constant CPU scalar must not turn the kernel into a CPU kernel (OmDet
    crashed: the C++ kernel read webgpu buffers)."""
    x, c = torch.randn(6, 9, 3), torch.tensor(2.65)
    out = torch.compile(lambda x: f(x, c))(x.to("webgpu"))
    assert out.device.type == "webgpu"
    torch.testing.assert_close(out.cpu(), f(x, c), atol=1e-5, rtol=1e-5)


def test_oversized_pooling():
    x = torch.randn(2, 300, 8, 8, device="webgpu", requires_grad=True)
    f = lambda x: torch.nn.functional.avg_pool2d(x, 2560, ceil_mode=True) * 2  # noqa: E731
    y = torch.compile(f)(x)
    y.square().sum().backward()
    torch.testing.assert_close(y, f(x))
    torch.testing.assert_close(x.grad, (y.detach() * 4 / 64).expand_as(x))


def test_sizes_from_square_roots():
    """BEiT: int(sqrt(n)) and quotients of sizes, with dynamic shapes."""
    def f(x):
        n = int(math.sqrt(x.shape[1]))
        return x.view(x.shape[0], n, n).transpose(1, 2) * 2 + int(x.shape[1] / n)

    c = torch.compile(f, dynamic=True)
    for n in (9, 49, 121, 36, 1849):
        x = torch.randn(3, n, device="webgpu")
        torch.testing.assert_close(c(x), f(x))


@pytest.mark.parametrize("f", [lambda n: math.sqrt((n - 1) / n), lambda n: n * 0.5, lambda n: 1 / n, lambda n: math.log(n), lambda n: n**0.5,
                               lambda n: math.exp(-n / 7), lambda n: (n // 2) / 3 + 1, lambda n: math.cos(n) * math.tanh(n / 50)])
def test_numbers_from_sizes(f):
    """BEiT's residual_scale = sqrt((n - 1) / n) was truncated to an integer."""
    c = torch.compile(lambda x: x * f(x.shape[1]), dynamic=True)
    for n in (5, 12, 33):
        x = torch.randn(3, n)
        torch.testing.assert_close(c(x.to(D)).cpu(), x * f(n), atol=1e-6, rtol=2e-6)


def test_channels_last_and_embedding_bag_layouts():
    """The kernels' strides and shapes must be those of PyTorch's meta functions."""
    from torch._subclasses.fake_utils import CrossRefFakeMode

    x = torch.randn(2, 4, 6, 6, device="webgpu").to(memory_format=torch.channels_last).requires_grad_()
    w = torch.randn(10, 3, device="webgpu", requires_grad=True)
    with CrossRefFakeMode():
        torch.nn.functional.adaptive_avg_pool2d(x, 4).sum().backward()
        for mode in ("sum", "mean", "max"):
            torch.nn.functional.embedding_bag(torch.tensor([[1, 2], [3, 4]], device="webgpu"), w, mode=mode).sum().backward()
