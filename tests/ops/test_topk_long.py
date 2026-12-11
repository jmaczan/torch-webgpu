"""topk over few long rows (two-stage path: chunk sorts, then a sort of the
chunks' top k) vs CPU: values exact, indices pointing at those values,
ties resolved to the lower index like the full sort."""

import pytest
import torch
import torch_webgpu  # noqa: F401

D = "webgpu"
pytestmark = pytest.mark.no_fallback


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [8192, 50000, 151936])
@pytest.mark.parametrize("k", [1, 50, 256])
def test_topk_long_rows(dtype, n, k):
    torch.manual_seed(n + k)
    x = torch.randn(2, n).to(dtype)
    x[0, 100:200] = float("-inf")
    x[1, ::3] = x[1, 5]  # many ties
    v, i = x.to(D).topk(k)
    rv, _ = x.topk(k)
    assert torch.equal(v.cpu(), rv)
    assert torch.equal(x.gather(1, i.cpu()), rv)
    # ties: indices increase within runs of equal values (stable order)
    same = v.cpu()[:, 1:] == v.cpu()[:, :-1]
    assert (i.cpu()[:, 1:][same] > i.cpu()[:, :-1][same]).all()


def test_topk_long_rows_edge_cases():
    x = torch.full((1, 9000), float("-inf"))
    x[0, 7] = 1.0
    v, i = x.to(D).topk(20)
    assert torch.equal(v.cpu(), x.topk(20)[0]) and int(i.max()) < 9000  # never a padding slot
    x = torch.randn(1, 9000)
    x[0, [3, 500]] = float("nan")
    v, i = x.to(D).topk(5)
    assert torch.isnan(v[0, :2].cpu()).all() and i[0, :2].tolist() == [3, 500]
    x = torch.randn(3, 9000, 2)
    v, i = x.to(D).topk(7, dim=1)
    assert torch.equal(v.cpu(), x.topk(7, dim=1)[0])
    assert torch.equal(x.gather(1, i.cpu()), v.cpu())
    v, i = x.to(D).topk(7, dim=1, largest=False)  # (full-sort path)
    assert torch.equal(v.cpu(), x.topk(7, dim=1, largest=False)[0])
