"""Recurrent networks: cells, sequences, packed sequences, gradients, double
backward and autocast. (PyTorch's OpInfo database has none of these.)"""

import copy

import pytest
import torch
import torch.nn as nn
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback


def flat(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, nn.utils.rnn.PackedSequence):
        return [x.data]
    return [t for y in x for t in flat(y)]


def compare(m, *args, tol=1e-5):
    d = copy.deepcopy(m).to("webgpu")
    outs = []
    for mod, dev in ((m, "cpu"), (d, "webgpu")):
        xs = [a.detach().clone().to(dev) if isinstance(a, torch.Tensor) else a.to(dev) for a in args]
        for x in xs:
            if isinstance(x, torch.Tensor):
                x.requires_grad_()
        out = flat(mod(*xs))
        sum((o * torch.arange(1, o.numel() + 1, device=dev).view(o.shape).cos()).sum() for o in out).backward()
        outs.append([o.detach().cpu() for o in out] + [p.grad.cpu() for p in mod.parameters()]
                    + [x.grad.cpu() for x in xs if isinstance(x, torch.Tensor) and x.grad is not None])
    assert len(outs[0]) == len(outs[1])
    for a, b in zip(outs[1], outs[0]):
        torch.testing.assert_close(a, b, atol=tol, rtol=1e-4)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("cell", [nn.LSTMCell, nn.GRUCell, nn.RNNCell])
def test_cells(cell, bias):
    compare(cell(7, 13, bias=bias), torch.randn(5, 7))


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU, nn.RNN])
@pytest.mark.parametrize("kw", [{}, {"num_layers": 2, "bidirectional": True}, {"batch_first": True, "bias": False}])
def test_sequences(kind, kw):
    compare(kind(6, 9, **kw), torch.randn(4, 5, 6))


def test_lstm_projection():
    compare(nn.LSTM(6, 9, proj_size=4), torch.randn(4, 5, 6))


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU])
def test_packed(kind):
    x = nn.utils.rnn.pack_padded_sequence(torch.randn(6, 3, 5), torch.tensor([6, 4, 1]))
    compare(kind(5, 8, bidirectional=True), x)


@pytest.mark.parametrize("cell", [nn.LSTMCell, nn.GRUCell])
def test_double_backward(cell):
    m = cell(3, 4)
    d = copy.deepcopy(m).to("webgpu")
    x = torch.randn(2, 3)

    def f(mod, x):
        x = x.requires_grad_()
        (g,) = torch.autograd.grad(flat(mod(x))[0].pow(2).sum(), x, create_graph=True)
        g.pow(2).sum().backward()
        return x.grad
    torch.testing.assert_close(f(d, x.to("webgpu")).cpu(), f(m, x.clone()), atol=1e-5, rtol=1e-3)


def test_autocast():
    m = nn.LSTM(6, 9)
    d = copy.deepcopy(m).to("webgpu")
    x = torch.randn(4, 5, 6)
    with torch.autocast("webgpu", dtype=torch.float16):
        y = d(x.to("webgpu"))[0]
    torch.testing.assert_close(y.cpu().float(), m(x)[0], atol=1e-2, rtol=1e-2)


def test_compiled():
    m = nn.GRU(6, 9).to("webgpu")
    x = torch.randn(3, 2, 6, device="webgpu")
    torch.testing.assert_close(torch.compile(m)(x)[0], m(x)[0])


@pytest.mark.parametrize("dim", [0, 1, None])
def test_weight_norm(dim):
    compare(nn.utils.parametrizations.weight_norm(nn.Linear(6, 4), dim=dim), torch.randn(3, 6))


@pytest.mark.parametrize("dt", [torch.int32, torch.int64, torch.uint8])
def test_integer_histc(dt):
    """Mixture-of-experts models count expert indices like this (CUDA takes
    integers, the CPU does not)."""
    x = torch.randint(0, 8, (100,), dtype=dt)
    h = torch.histc(x.to("webgpu"), bins=8, min=0, max=7)
    assert h.dtype == dt
    assert torch.equal(h.cpu().long(), torch.bincount(x.long(), minlength=8))
