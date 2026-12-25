import pytest
import torch
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"


def run(dev, logits, targets, il, tl, dtype=torch.float32, **kw):
    x = logits.detach().to(dtype).clone().to(dev).requires_grad_()
    loss = F.ctc_loss(x.log_softmax(-1), targets.to(dev), il, tl, **kw)
    w = torch.arange(1, loss.numel() + 1, device=dev, dtype=dtype).view(loss.shape)
    (loss * w).sum().backward()
    return loss.detach().cpu(), x.grad.cpu()


def compare(*args, tol=5e-4, **kw):
    # (float32 on the CPU needs the same tolerances)
    for a, b in zip(run(D, *args, **kw), run("cpu", *args, dtype=torch.float64, **kw)):
        torch.testing.assert_close(a, b.float(), atol=tol, rtol=1e-5, equal_nan=True)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_batch(flat, reduction):
    T, N, C = 50, 7, 11
    tl = torch.tensor([20, 1, 0, 7, 13, 20, 5])
    il = torch.tensor([50, 50, 30, 20, 41, 45, 50])
    t = torch.randint(1, C, (N, 20))
    if flat:
        t = torch.cat([row[:n] for row, n in zip(t, tl)])
    compare(torch.randn(T, N, C), t, il, tl, reduction=reduction)


def test_repeated_labels_and_other_blank():
    t = torch.tensor([[1, 1, 1, 2, 2], [3, 0, 0, 3, 3]])
    compare(torch.randn(30, 2, 5), t, torch.tensor([30, 25]), torch.tensor([5, 5]), blank=4, reduction="none")


def test_confident_predictions():
    """Large logits: probabilities underflow, and the alignment is unique."""
    compare(torch.randn(40, 3, 6) * 60, torch.randint(1, 6, (3, 9)), torch.full((3,), 40), torch.full((3,), 9), reduction="none", tol=2e-3)


@pytest.mark.parametrize("zero_infinity", [False, True])
def test_impossible_alignment(zero_infinity):
    t = torch.randint(1, 5, (3, 8))
    il, tl = torch.tensor([4, 20, 20]), torch.tensor([8, 8, 3])
    a = run(D, torch.randn(20, 3, 5), t, il, tl, reduction="none", zero_infinity=zero_infinity)
    assert (a[0][0].item() == (0.0 if zero_infinity else float("inf"))) and a[0][1:].isfinite().all()
    assert a[1][:, 1:].isfinite().all()
    if zero_infinity:
        assert a[1].isfinite().all() and not a[1][:, 0].any()


def test_long_targets():
    """More positions than a workgroup has invocations."""
    compare(torch.randn(700, 2, 40), torch.randint(1, 40, (2, 300)), torch.tensor([700, 650]), torch.tensor([300, 260]), reduction="none", tol=2e-3)


def test_device_lengths_and_unbatched():
    x = torch.randn(20, 5)
    t = torch.tensor([1, 2, 3])
    for il, tl in ((torch.tensor(20), torch.tensor(3)), (torch.tensor(20, device=D), torch.tensor(3, device=D))):
        got = F.ctc_loss(x.to(D).log_softmax(-1), t.to(D), il, tl)
        torch.testing.assert_close(got.cpu(), F.ctc_loss(x.log_softmax(-1), t, torch.tensor(20), torch.tensor(3)))


def test_gradient_is_the_derivative():
    """Without a log_softmax in front (where the CPU's gradient is off by
    softmax(input)): finite differences in float64."""
    x = torch.randn(8, 1, 5).double().log_softmax(2)
    t = torch.tensor([[1, 2]])

    def loss(y):
        return F.ctc_loss(y, t.to(y.device), [8], [2], reduction="sum")
    z = x.float().to(D).requires_grad_()
    loss(z).backward()
    fd = torch.zeros(8, 5)
    for i in range(8):
        for c in range(5):
            e = torch.zeros_like(x)
            e[i, 0, c] = 1e-5
            fd[i, c] = (loss(x + e) - loss(x - e)) / 2e-5
    torch.testing.assert_close(z.grad[:, 0].cpu(), fd, atol=1e-5, rtol=1e-4)
