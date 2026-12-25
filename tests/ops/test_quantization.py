"""Fake quantization and quantization-aware training against the CPU."""

import copy
import warnings

import pytest
import torch
import torch.ao.quantization as Q
import torch.nn as nn
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback
D = "webgpu"
INF = float("inf")
A = torch.ops.aten


def same(f, *args):
    out, ref = f(*[a.to(D) for a in args]), f(*args)
    out, ref = (out, ref) if isinstance(ref, tuple) else ((out,), (ref,))
    for x, e in zip(out, ref):
        assert x.dtype == e.dtype and x.shape == e.shape
        torch.testing.assert_close(x.cpu(), e, rtol=1e-5, atol=1e-5)


def test_special_values():
    x = torch.tensor([float("nan"), INF, -INF, 0.25, 0.75, -0.25, 1e30, -0.0])
    s, z = torch.tensor(0.5), torch.tensor(3)
    same(lambda x: A.fake_quantize_per_tensor_affine_cachemask(x, 0.5, 3, 0, 10), x)
    for on in (0, 1):
        same(lambda x, s, z, on: A._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(x[1:], s, z, on, 0, 10), x, s, z, torch.tensor(on))
    # (the CPU's per-channel version overflows for large values)
    y = x[[0, 2, 3, 4, 5, 7]]
    same(lambda x, s, z: A.fake_quantize_per_channel_affine_cachemask(x, s, z, 0, 0, 10), y, s.expand(6), z.expand(6).int())


@pytest.mark.parametrize("z", [0.0, 2.5, 3.5, -3.5, -2.4, 200.0])
def test_learnable(z):
    x, g = torch.randn(5, 6, 7) * 40, torch.randn(5, 6, 7)
    s, zp = torch.tensor([0.3]), torch.tensor([z])
    same(lambda x, s, z: torch._fake_quantize_learnable_per_tensor_affine(x, s, z, -128, 127, 0.5), x, s, zp)
    same(lambda g, x, s, z: A._fake_quantize_learnable_per_tensor_affine_backward(g, x, s, z, -128, 127, 0.5), g, x, s, zp)
    s, zp = torch.rand(6) + 0.1, z + torch.arange(6.0) / 4
    same(lambda x, s, z: torch._fake_quantize_learnable_per_channel_affine(x, s, z, 1, -128, 127, 0.5), x, s, zp)
    same(lambda g, x, s, z: A._fake_quantize_learnable_per_channel_affine_backward(g, x, s, z, 1, -128, 127, 0.5), g, x, s, zp)


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("observe,quantize", [(1, 1), (1, 0), (0, 1), (0, 0)])
def test_moving_average(per_channel, symmetric, observe, quantize):
    n = 4 if per_channel else 1
    x = torch.randn(4, 3, 5) + torch.tensor([0.0, 4.0, -4.0, 1e-9]).view(4, 1, 1) * per_channel
    x[3] *= 1e-6 if per_channel else 1  # tiny scales are raised
    starts = [([INF] * n, [-INF] * n), ([-1.0] * n, [2.5] * n)] + ([([], [])] if per_channel else [(INF, -INF)])
    for lo, hi in starts:
        for q in ((0, 255), (-128, 127), (0, 127)):
            def f(x, on, fq):
                st = [torch.tensor(lo, device=x.device), torch.tensor(hi, device=x.device), torch.ones(n, device=x.device),
                      torch.zeros(n, dtype=torch.int32, device=x.device)]
                r = torch._fused_moving_avg_obs_fq_helper(x, on, fq, *st, 0.1, *q, 0, per_channel, symmetric)
                return (*r, *st)
            same(f, x, torch.tensor([observe]), torch.tensor([quantize]))


def net():
    return nn.Sequential(Q.QuantStub(), nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 4, 3), nn.ReLU(), nn.Flatten(),
                         nn.Linear(4 * 36, 5), Q.DeQuantStub())


def learnable_config():
    from torch.ao.quantization._learnable_fake_quantize import _LearnableFakeQuantize as L

    kw = dict(observer=Q.MovingAverageMinMaxObserver, zero_point=0.0, use_grad_scaling=True)
    return Q.QConfig(activation=L.with_args(quant_min=0, quant_max=255, scale=0.1, **kw),
                     weight=L.with_args(quant_min=-128, quant_max=127, dtype=torch.qint8, scale=0.01, **kw))


@pytest.mark.parametrize("config", ["x86", "qnnpack", "learnable"])
def test_qat_training(config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = net().train()
        ref.qconfig = learnable_config() if config == "learnable" else Q.get_default_qat_qconfig(config)
        ref = Q.prepare_qat(Q.fuse_modules_qat(ref, [["1", "2", "3"], ["4", "5"]]))
    dev = copy.deepcopy(ref).to(D)
    x, y = torch.randn(4, 4, 3, 8, 8), torch.randint(0, 5, (4, 4))
    losses = []
    for m, d in ((ref, "cpu"), (dev, D)):
        opt = torch.optim.SGD(m.parameters(), 0.01)
        for i in range(4):
            loss = nn.functional.cross_entropy(m(x[i].to(d)), y[i].to(d))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach().cpu())
    # (an entry at a rounding boundary may go either way)
    torch.testing.assert_close(torch.stack(losses[4:]), torch.stack(losses[:4]), rtol=1e-2, atol=1e-2)
    for a, b in zip(dev.buffers(), ref.buffers()):
        assert a.shape == b.shape and (a.cpu().double() - b.double()).abs().max() <= 1e-2 * b.double().abs().max() + 1
