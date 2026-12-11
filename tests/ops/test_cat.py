"""torch.cat vs CPU: the one-dispatch kernel (same dtype, contiguous output,
<= 4 dims, <= 8 inputs) and the per-input fallback, bit-exact."""

import pytest
import torch
import torch_webgpu  # noqa: F401

D = "webgpu"
pytestmark = pytest.mark.no_fallback

DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.int8, torch.uint8,
          torch.bool, torch.complex64]


def rand(shape, dtype):
    if dtype == torch.bool:
        return torch.rand(shape) > 0.5
    if dtype.is_complex:
        return torch.randn(shape, dtype=dtype)
    if dtype.is_floating_point:
        return torch.randn(shape).to(dtype)
    return torch.randint(-100 if dtype.is_signed else 0, 100, shape, dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_cat_dims(dtype, dim):
    torch.manual_seed(0)
    xs = []
    for n in (3, 1, 5):
        shape = [2, 3, 4]
        shape[dim] = n
        xs.append(rand(shape, dtype))
    out = torch.cat([x.to(D) for x in xs], dim)
    assert torch.equal(out.cpu(), torch.cat(xs, dim))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.uint8])
def test_cat_strided_and_aliased(dtype):
    """Transposed / sliced inputs, and views of one buffer (rotate_half:
    cat(-x[..., h:], x[..., :h]))."""
    x = rand((4, 6, 8), dtype)
    xd = x.to(D)
    assert torch.equal(torch.cat([xd.transpose(0, 1), xd[:2].transpose(0, 1)], 1).cpu(),
                       torch.cat([x.transpose(0, 1), x[:2].transpose(0, 1)], 1))
    assert torch.equal(torch.cat([xd[..., 4:], xd[..., :4]], -1).cpu(), torch.cat([x[..., 4:], x[..., :4]], -1))
    assert torch.equal(torch.cat([xd, xd, xd], 0).cpu(), torch.cat([x, x, x], 0))


def test_cat_many_and_edge_cases():
    xs = [torch.randn(2, k) for k in range(1, 12)]  # more inputs than one kernel takes
    assert torch.equal(torch.cat([x.to(D) for x in xs], 1).cpu(), torch.cat(xs, 1))
    a, e = torch.randn(3, 4), torch.empty(0, 4)
    assert torch.equal(torch.cat([a.to(D), e.to(D), a.to(D)]).cpu(), torch.cat([a, e, a]))
    assert torch.equal(torch.cat([a.to(D), torch.empty(0).to(D)]).cpu(), torch.cat([a, torch.empty(0)]))
    v = torch.randn(5)
    assert torch.equal(torch.cat([v.to(D), v.to(D)]).cpu(), torch.cat([v, v]))
    five = [torch.randn(1, 2, 1, 3, 2) for _ in range(2)]  # > 4 dims
    assert torch.equal(torch.cat([t.to(D) for t in five], 3).cpu(), torch.cat(five, 3))
    # mixed dtypes promote (fallback path)
    assert torch.equal(torch.cat([a.to(D), a.half().to(D)]).cpu(), torch.cat([a, a.half()]))
    # out= into a non-contiguous view
    big = torch.zeros(6, 8)
    bd = big.to(D)
    torch.cat([a.to(D), a.to(D)], out=bd[:, ::2])
    torch.cat([a, a], out=big[:, ::2])
    assert torch.equal(bd.cpu(), big)


def test_cat_one_dispatch():
    if not torch.webgpu.profiler.is_supported():
        pytest.skip("no timestamp queries")
    xs = [torch.randn(2, 3, device=D) for _ in range(3)]
    with torch.webgpu.profiler.profile() as p:
        torch.cat(xs, 1)
    assert [r.name for r in p.records] == ["cat"]
