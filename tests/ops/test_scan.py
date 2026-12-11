"""cumsum / cumprod vs CPU, incl. long rows (chunked multi-workgroup path:
rows of >= 8192 elements, <= 64 rows)."""

import pytest
import torch
import torch_webgpu  # noqa: F401

D = "webgpu"
pytestmark = pytest.mark.no_fallback


@pytest.mark.parametrize("n", [1, 300, 8191, 8192, 151936, 1_000_003])
def test_cumsum_long_rows(n):
    torch.manual_seed(n)
    x = torch.randn(n)
    out = x.to(D).cumsum(0).cpu()
    torch.testing.assert_close(out.double(), x.double().cumsum(0), atol=2e-3, rtol=1e-4)
    xi = torch.randint(-5, 5, (n,))
    assert torch.equal(xi.to(D).cumsum(0).cpu(), xi.cumsum(0))


@pytest.mark.parametrize("shape,dim", [((3, 20000, 2), 1), ((2, 9000), -1), ((9000, 2), 0), ((70, 9000), 1)])
def test_cumsum_dims_and_dtypes(shape, dim):
    x = torch.randn(shape)
    torch.testing.assert_close(x.to(D).cumsum(dim).cpu(), x.cumsum(dim), atol=1e-3, rtol=1e-4)
    xi = torch.randint(-3, 4, shape, dtype=torch.int8)
    assert torch.equal(xi.to(D).cumsum(dim).cpu(), xi.cumsum(dim))  # promotes to int64
    xb = torch.rand(shape) > 0.5
    assert torch.equal(xb.to(D).cumsum(dim).cpu(), xb.cumsum(dim))
    xh = torch.rand(shape).half()
    torch.testing.assert_close(xh.to(D).cumsum(dim, dtype=torch.float32).cpu(), xh.cumsum(dim, dtype=torch.float32),
                               atol=1e-2, rtol=1e-3)


def test_cumprod_long_rows():
    x = torch.rand(20000) * 0.02 + 0.99
    torch.testing.assert_close(x.to(D).cumprod(0).cpu(), x.cumprod(0), rtol=1e-3, atol=1e-30)
    xi = torch.randint(-1, 2, (10000,))
    xi[:40] = 2
    assert torch.equal(xi.to(D).cumprod(0).cpu(), xi.cumprod(0))


def test_top_p_sampling_shape():
    """The sampling pattern: sort probabilities, cumsum, threshold."""
    p = torch.rand(2, 151936).softmax(-1)
    sp, _ = p.sort(-1, descending=True)
    ref = sp.cumsum(-1) <= 0.9
    got = sp.to(D).cumsum(-1).cpu() <= 0.9
    assert (got != ref).sum() <= 2  # boundary ties within rounding


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("log", [False, True])
def test_softmax_long_rows(dtype, log):
    """Vocabulary-size rows (parallel reductions instead of one workgroup
    per row), incl. -inf logits and a row that is all -inf but one."""
    torch.manual_seed(0)
    x = (torch.randn(3, 151936) * 5).to(dtype)
    x[1, ::7] = float("-inf")
    x[2] = float("-inf")
    x[2, 11] = 0.5
    f = (lambda t: t.log_softmax(-1)) if log else (lambda t: t.softmax(-1))
    ref, out = f(x), f(x.to(D)).cpu()
    assert out.dtype == ref.dtype
    # (log-probabilities reach ~-60: float32 differences of a few ulps there)
    atol, rtol = (1e-4, 1.3e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)
    # dim 0 of a transposed view
    xt = torch.randn(20000, 2)
    torch.testing.assert_close(xt.to(D).softmax(0).cpu(), xt.softmax(0), atol=1e-6, rtol=1e-5)
