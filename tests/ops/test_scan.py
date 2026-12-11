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
