"""segment_reduce, fake quantization, fractional pooling and out= reductions
against the CPU."""

import pytest
import torch
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"


def same(f, *xs, grad=True, tol=1e-5, weight=torch.cos):
    res = []
    for dev in ("cpu", D):
        a = [x.detach().to(dev).requires_grad_(grad and x.is_floating_point()) for x in xs]
        out = f(*a)
        out = list(out) if isinstance(out, (tuple, list)) else [out]
        if grad:
            y = out[0].nan_to_num(0, 0, 0)
            (y * weight(torch.arange(1, y.numel() + 1, device=dev).view(y.shape))).sum().backward()
        res.append([o.detach().cpu() for o in out] + [x.grad.cpu() for x in a if x.grad is not None])
    assert len(res[0]) == len(res[1])
    for p, q in zip(*res):
        torch.testing.assert_close(q, p, atol=tol, rtol=tol, equal_nan=True)


@pytest.mark.parametrize("initial", [None, 2.0])
@pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min", "prod"])
def test_segment_reduce(reduce, initial):
    x = torch.randint(-3, 4, (9, 5)).float()  # ties and zeros
    kw = {"initial": initial}
    # (the CPU splits the gradient between equal extrema only if it's positive)
    w = torch.sqrt if reduce in ("max", "min") else torch.cos
    same(lambda x: torch.segment_reduce(x, reduce, lengths=torch.tensor([2, 0, 4, 3], device=x.device), **kw), x, weight=w)
    same(lambda x: torch.segment_reduce(x, reduce, offsets=torch.tensor([0, 1, 9], device=x.device), **kw), x[:, 0], weight=w)
    same(lambda x: torch.segment_reduce(x, reduce, lengths=torch.tensor([[2, 4], [3, 3]], device=x.device), axis=1, **kw), torch.randn(2, 6, 3), weight=w)


def test_segment_reduce_errors():
    with pytest.raises(RuntimeError, match="sum to"):
        torch.segment_reduce(torch.ones(5, device=D), "sum", lengths=torch.tensor([1, 2], device=D))


@pytest.mark.parametrize("zero_point", [0, 3])
def test_fake_quantize(zero_point):
    x = torch.randn(4, 6) * 5
    s, z = torch.tensor([0.05, 0.1, 0.2, 0.013]), torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    same(lambda x: torch.fake_quantize_per_tensor_affine(x, 0.03, zero_point, -128, 127), x)
    same(lambda x: torch.fake_quantize_per_tensor_affine(x, torch.tensor(0.03, device=x.device), torch.tensor(zero_point, device=x.device), 0, 255), x)
    same(lambda x: torch.fake_quantize_per_channel_affine(x, s.to(x.device), z.to(x.device), 0, -128, 127), x)


@pytest.mark.parametrize("shape,k,o", [((2, 3, 9, 11), 2, (4, 7)), ((3, 8, 8), (3, 2), (5, 1)), ((2, 2, 7, 8, 9), 2, (3, 4, 5)), ((2, 6, 6, 6), (1, 2, 3), 3)])
def test_fractional_max_pool(shape, k, o):
    nd = 2 if len(shape) == 4 and isinstance(o, tuple) and len(o) == 2 or len(shape) == 3 else 3
    x = torch.randn(shape)
    batch = shape[0] if len(shape) == nd + 2 else 1
    u = torch.rand(batch, shape[-nd - 1], nd)
    f = F.fractional_max_pool2d if nd == 2 else F.fractional_max_pool3d
    same(lambda x: f(x, k, output_size=o, return_indices=True, _random_samples=u.to(x.device)), x)


def test_reductions_out():
    x = torch.randn(3, 4)
    x[0, 1] = float("nan")
    b = x > 0
    fs = [lambda x, b, o: torch.all(b, 1, out=o(torch.bool)), lambda x, b, o: torch.any(b, 0, keepdim=True, out=o(torch.uint8)),
          lambda x, b, o: torch.all(b, out=o(torch.bool)), lambda x, b, o: torch.any(b, out=o(torch.bool)),
          lambda x, b, o: torch.nansum(x, 1, out=o()), lambda x, b, o: torch.prod(x, 1, out=o()), lambda x, b, o: torch.max(x[1:], out=o()),
          lambda x, b, o: torch.min(x[1:], out=o()), lambda x, b, o: torch.std(x, 1, out=o()), lambda x, b, o: torch.var(x, 0, correction=0, out=o())]
    for f in fs:
        r = [f(x.to(d), b.to(d), lambda dt=torch.float32: torch.empty(0, dtype=dt, device=d)).cpu() for d in ("cpu", D)]  # noqa: B023
        torch.testing.assert_close(r[1], r[0], equal_nan=True)
