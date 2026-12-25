"""Fused optimizers and GradScaler kernels against the CPU implementations."""

import copy

import pytest
import torch
import torch_webgpu  # noqa: F401


@pytest.fixture(autouse=True)
def _no_fallback(request):
    if not request.node.get_closest_marker("allow_fallback"):
        request.getfixturevalue("no_fallback")

SHAPES = [(7, 5), (33,), (), (3, 1, 65), (257, 3)]


def _params(dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(s, generator=g).to(dtype) for s in SHAPES]


def _run(cls, kwargs, dtype, device, steps=4, fused=True):
    ps = [p.to(device).requires_grad_() for p in _params(dtype)]
    opt = cls(ps, fused=fused, **kwargs)
    for k in range(steps):
        for p, g in zip(ps, _params(dtype, seed=k + 1)):
            p.grad = g.to(device)
        opt.step()
    states = [opt.state[p] for p in ps]
    return [p.detach().cpu() for p in ps], [
        {k: v.cpu() for k, v in s.items() if isinstance(v, torch.Tensor)} for s in states]


CASES = [
    (torch.optim.Adam, dict(lr=1e-2)),
    (torch.optim.Adam, dict(lr=1e-2, weight_decay=0.1, amsgrad=True)),
    (torch.optim.Adam, dict(lr=1e-2, betas=(0.0, 0.9), maximize=True)),
    (torch.optim.Adam, dict(lr=1e-2, betas=(0.9, 0.0))),
    (torch.optim.AdamW, dict(lr=1e-2, weight_decay=0.1)),
    (torch.optim.AdamW, dict(lr=1e-2, amsgrad=True, maximize=True)),
    (torch.optim.SGD, dict(lr=1e-2)),
    (torch.optim.SGD, dict(lr=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.01)),
    (torch.optim.SGD, dict(lr=1e-2, momentum=0.9, nesterov=True, maximize=True)),
    (torch.optim.Adagrad, dict(lr=1e-2, lr_decay=0.1, weight_decay=0.01)),
    (torch.optim.Adagrad, dict(lr=1e-2, maximize=True)),
]


@pytest.mark.parametrize("cls,kwargs", CASES, ids=[f"{c.__name__}-{i}" for i, (c, _) in enumerate(CASES)])
def test_fused_matches_cpu(cls, kwargs):
    pd, sd = _run(cls, kwargs, torch.float32, "webgpu")
    pc, sc = _run(cls, kwargs, torch.float32, "cpu", fused=False)
    for a, b in zip(pd, pc):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    for a, b in zip(sd, sc):
        assert a.keys() == b.keys()
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=1e-6, rtol=1e-5, check_dtype=False)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 5e-3), (torch.bfloat16, 3e-2)])
@pytest.mark.parametrize("cls", [torch.optim.AdamW, torch.optim.SGD])
def test_fused_half(cls, dtype, tol):
    kw = dict(lr=1e-1, momentum=0.9) if cls is torch.optim.SGD else dict(lr=1e-1, eps=1e-3)
    pd, _ = _run(cls, kw, dtype, "webgpu")
    pc, _ = _run(cls, kw, torch.float32, "cpu", fused=False)
    for a, b in zip(pd, pc):
        assert a.dtype == dtype
        torch.testing.assert_close(a.float(), b, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_views_leave_neighbours_alone(dtype):
    """Parameters that are odd-offset / strided views of a larger buffer
    (the CPU fused kernels ignore strides, so compare with plain sub_)."""
    def run(device):
        base = torch.arange(60, dtype=torch.float32).div(16).to(dtype).to(device)
        ps = [base[1:12], base[20:40].view(4, 5).t()[1:3], base[41:60:2]]
        for p in ps:
            p.grad = torch.full_like(p, 0.5)
        torch._fused_sgd_(ps, [p.grad for p in ps], [], weight_decay=0.0, momentum=0.0, lr=1.0, dampening=0.0,
                          nesterov=False, maximize=False, is_first_step=False)
        return base.cpu()
    torch.testing.assert_close(run("webgpu"), _expected_views(dtype))


def _expected_views(dtype):
    base = torch.arange(60, dtype=torch.float32).div(16)
    for v in (base[1:12], base[20:40].view(4, 5).t()[1:3], base[41:60:2]):
        v.sub_(0.5)
    return base.to(dtype)


def test_tensor_lr():
    kw = dict(lr=torch.tensor(1e-2))
    pd, _ = _run(torch.optim.AdamW, kw, torch.float32, "webgpu")
    pc, _ = _run(torch.optim.AdamW, dict(lr=1e-2), torch.float32, "cpu", fused=False)
    for a, b in zip(pd, pc):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bad", [None, float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("n", [1, 6, 101])
def test_amp_unscale(dtype, bad, n):
    gs = [torch.arange(n, dtype=dtype) / 4, torch.ones(3, 4, dtype=dtype).t()]
    if bad is not None:
        gs[0][n - 1] = bad
    dev = [g.to("webgpu") for g in gs]
    found = torch.zeros(1, device="webgpu")
    torch._amp_foreach_non_finite_check_and_unscale_(dev, found, torch.full((1,), 0.5, device="webgpu"))
    assert found.item() == float(bad is not None)
    if bad is None:
        for d, g in zip(dev, gs):
            torch.testing.assert_close(d.cpu(), g * 0.5)


def test_amp_unscale_ignores_neighbour_of_odd_view():
    base = torch.ones(4, dtype=torch.bfloat16, device="webgpu")
    base[3] = float("inf")
    found = torch.zeros(1, device="webgpu")
    torch._amp_foreach_non_finite_check_and_unscale_([base[:3]], found, torch.full((1,), 0.5, device="webgpu"))
    assert found.item() == 0
    assert base.cpu().tolist() == [0.5, 0.5, 0.5, float("inf")]


def test_amp_update_scale():
    def run(device):
        scale, tracker = torch.full((1,), 8.0, device=device), torch.zeros(1, dtype=torch.int32, device=device)
        hist = []
        for f in (0, 0, 0, 1, 0, 0, 0):
            torch._amp_update_scale_(scale, tracker, torch.full((1,), float(f), device=device), 2.0, 0.5, 2)
            hist.append((scale.item(), tracker.item()))
        scale.fill_(3e38)
        tracker.fill_(1)
        torch._amp_update_scale_(scale, tracker, torch.zeros(1, device=device), 2.0, 0.5, 2)
        return hist + [(scale.item(), tracker.item())]
    assert run("webgpu") == run("cpu")


@pytest.mark.allow_fallback  # GradScaler computes 1 / scale in float64
@pytest.mark.parametrize("fused", [True, False])
def test_grad_scaler_training(fused):
    """A step with infinite gradients is skipped and lowers the scale."""
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    x = torch.randn(4, 8)

    def run(device, fused):
        m = copy.deepcopy(base).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2, fused=fused)
        scaler = torch.amp.GradScaler(device, init_scale=1024.0, growth_interval=2)
        scales = []
        for k in range(6):
            opt.zero_grad()
            loss = m(x.to(device)).square().mean()
            if k == 2:
                loss = loss * float("inf")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scales.append(scaler.get_scale())
        return [p.detach().cpu() for p in m.parameters()], scales

    pd, sd = run("webgpu", fused)
    pc, sc = run("cpu", False)
    assert sd == sc
    for a, b in zip(pd, pc):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
