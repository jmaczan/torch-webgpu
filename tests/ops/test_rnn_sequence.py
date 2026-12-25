"""Whole-sequence LSTM / GRU / RNN layers (csrc/ops/rnn_sequence.cpp): both
forms of the recurrence against the CPU, and what must not take them."""

import copy
import itertools

import pytest
import torch
import torch.nn as nn
import torch_webgpu  # noqa: F401
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pack_sequence

pytestmark = pytest.mark.no_fallback

KINDS = [nn.LSTM, nn.GRU, nn.RNN]


@pytest.fixture(params=["sequence", "steps", "matmul"])
def path(request, monkeypatch):
    """"sequence" is the default for hidden sizes up to 128."""
    monkeypatch.setenv("TORCH_WEBGPU_RNN", request.param if request.param != "sequence" else "")
    return request.param


def flat(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, PackedSequence):
        return [x.data]
    return [t for y in x if y is not None for t in flat(y)]


def kernels(f):
    """The recurrent kernels f runs (None without timestamp queries)."""
    if not torch.webgpu.profiler.is_supported():
        f()
        return None
    with torch.webgpu.profiler.profile() as prof:
        f()
    return {r.name for r in prof.records if r.name.startswith("rnn_") or "_cell" in r.name}


def run(m, x, hx=None, outputs=slice(None), create_graph=False):
    """Outputs and all gradients, on the module's device."""
    dev = next(m.parameters()).device
    m.zero_grad()
    leaves = []

    def leaf(t):
        t = t.detach().clone().to(dev)
        if t.is_floating_point():
            t.requires_grad_()
            leaves.append(t)
        return t
    if isinstance(x, PackedSequence):
        x = PackedSequence(leaf(x.data), x.batch_sizes, x.sorted_indices.to(dev), x.unsorted_indices.to(dev))
    else:
        x = leaf(x)
    if hx is not None:
        hx = tuple(leaf(h) for h in hx) if isinstance(hx, tuple) else leaf(hx)
    out = flat(m(x, hx))
    loss = sum((o.float() * torch.arange(1., o.numel() + 1).cos().view(o.shape).to(dev)).sum() for o in out[outputs])
    inputs = leaves + [p for p in m.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, inputs, create_graph=create_graph, allow_unused=True)
    if create_graph:
        second = torch.autograd.grad(sum(g.pow(2).sum() for g in grads if g is not None), inputs, allow_unused=True)
        grads = grads + second
    return [t if t is None else t.detach().cpu() for t in out + list(grads)]


def compare(m, x, hx=None, tol=2e-5, rtol=2e-4, expect=None, **kw):
    ref = run(m, x, hx, **kw)
    d = copy.deepcopy(m).to("webgpu")
    got = []
    ran = kernels(lambda: got.extend(run(d, x, hx, **kw)))
    if expect is not None and ran is not None:
        assert ran == expect
    assert len(ref) == len(got)
    for a, b in zip(got, ref):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, atol=tol, rtol=rtol)


def names(path):
    n = "rnn_sequence" if path == "sequence" else "rnn_step"
    return {n, n + "_backward"}


def state(kind, *size):
    h = torch.randn(*size)
    return (h, torch.randn(*size)) if kind is nn.LSTM else h


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("kw", [{}, {"num_layers": 2, "bidirectional": True}, {"batch_first": True, "bias": False}, {"num_layers": 3}])
def test_configurations(path, kind, kw):
    m = kind(6, 9, **kw)
    n = kw.get("num_layers", 1) * (2 if kw.get("bidirectional") else 1)
    x = torch.randn(5, 7, 6) if kw.get("batch_first") else torch.randn(7, 5, 6)
    compare(m, x, state(kind, n, 5, 9), expect=names(path))
    compare(m, x)


# Units per workgroup, lanes per unit, rows per group: all their edges.
@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU])
@pytest.mark.parametrize("hidden,batch", [(1, 1), (3, 2), (16, 3), (33, 4), (64, 5), (127, 1), (128, 9)])
def test_sizes(path, kind, hidden, batch):
    compare(kind(5, hidden, bidirectional=True), torch.randn(4, batch, 5), state(kind, 2, batch, hidden), expect=names(path))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("lengths", [[6, 4, 1], [3, 3, 3], [1], [2, 7, 7, 1, 5, 3]])
def test_packed(path, kind, lengths):
    x = pack_sequence([torch.randn(n, 5) for n in lengths], enforce_sorted=False)
    m = kind(5, 8, num_layers=2, bidirectional=True)
    compare(m, x, state(kind, 4, len(lengths), 8), expect=names(path))


def test_relu(path):
    compare(nn.RNN(6, 9, nonlinearity="relu"), torch.randn(4, 5, 6), torch.rand(1, 5, 9), expect=names(path))


@pytest.mark.parametrize("kind", KINDS)
def test_output_subsets(path, kind):
    """Only y, only h_n, only c_n: the other gradients are undefined."""
    m, x = kind(4, 7, num_layers=2, bidirectional=True), torch.randn(3, 5, 4)
    for k in range(3 if kind is nn.LSTM else 2):
        compare(m, x, state(kind, 4, 5, 7), outputs=slice(k, k + 1), expect=names(path))


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU])
def test_frozen_weights(path, kind):
    x = torch.randn(3, 2, 4)
    for frozen in itertools.product([False, True], repeat=4):
        m = kind(4, 6)
        for p, f in zip(m.parameters(), frozen):
            p.requires_grad_(not f)
        compare(m, x, expect=names(path))


@pytest.mark.parametrize("kind,hidden,batch", [(nn.LSTM, 130, 9), (nn.GRU, 260, 6), (nn.RNN, 300, 2), (nn.LSTM, 1030, 4)])
def test_large_states(kind, hidden, batch):
    compare(kind(5, hidden, bidirectional=True), torch.randn(4, batch, 5), state(kind, 2, batch, hidden), tol=1e-4, rtol=1e-3, expect=names("steps"))


def test_long_sequence(path):
    """More steps than one dispatch of the sequence form takes."""
    m = nn.LSTM(3, 128 if path == "sequence" else 8)
    compare(m, torch.randn(600, 2, 3), expect=names(path))


def test_unbatched_and_noncontiguous(path):
    m = nn.LSTM(6, 9)
    compare(m, torch.randn(7, 6))
    x, h = torch.randn(6, 5, 7), torch.randn(1, 9, 5, 2)
    d = copy.deepcopy(m).to("webgpu")
    y = d(x.to("webgpu").permute(2, 1, 0), tuple(h.to("webgpu").transpose(1, 2).unbind(-1)))[0]
    torch.testing.assert_close(y.cpu(), m(x.permute(2, 1, 0), tuple(h.transpose(1, 2).contiguous().unbind(-1)))[0])


@pytest.mark.parametrize("kind", KINDS)
def test_double_backward(path, kind):
    x = pack_padded_sequence(torch.randn(4, 3, 3), torch.tensor([4, 2, 1]), enforce_sorted=False)
    for inp in (torch.randn(4, 3, 3), x):
        compare(kind(3, 5, bidirectional=True), inp, state(kind, 2, 3, 5), create_graph=True, tol=1e-4, rtol=2e-3)


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU])
def test_double_backward_dependent_inputs(path, kind):
    """The initial state is a function of the weights: that path must be
    counted once."""
    def f(m, x):
        w = m.weight_hh_l0
        h = w[:5, :5].tanh().expand(1, 5, 5)
        y = m(x, (h, h * 2) if kind is nn.LSTM else h)[0]
        (g,) = torch.autograd.grad(y.pow(2).sum(), w, create_graph=True)
        return torch.autograd.grad(g.pow(2).sum(), w)[0].cpu()
    m, x = kind(3, 5), torch.randn(4, 5, 3)
    torch.testing.assert_close(f(copy.deepcopy(m).to("webgpu"), x.to("webgpu")), f(m, x), atol=1e-4, rtol=2e-3)


def test_dropout(path):
    """Same random stream and results as the composite implementation."""
    m, x = nn.LSTM(4, 6, num_layers=3, dropout=0.5).to("webgpu"), torch.randn(5, 2, 4, device="webgpu")

    def f():
        torch.manual_seed(3)
        torch.webgpu.manual_seed(3)
        return m(x)[0]
    y = f()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TORCH_WEBGPU_RNN", "composite")
        torch.testing.assert_close(y, f())
    assert not torch.equal(y, m(x)[0])
    m.eval()
    torch.testing.assert_close(m(x)[0], m(x)[0], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", KINDS)
def test_half_precision(path, kind, dtype):
    m, x = kind(6, 9, num_layers=2), torch.randn(4, 5, 6)
    d, ref = copy.deepcopy(m).to("webgpu"), m(x)[0]
    ref.sum().backward()
    with torch.autocast("webgpu", dtype=dtype):
        out = d(x.to("webgpu"))
    assert {t.dtype for t in flat(out)} == {dtype}
    out[0].float().sum().backward()
    h = copy.deepcopy(m).to("webgpu", dtype)
    y = h(x.to("webgpu", dtype))[0]
    y.float().sum().backward()
    assert y.dtype == h.weight_hh_l0.grad.dtype == dtype
    for r, a in ((d, out[0]), (h, y)):
        torch.testing.assert_close(a.float().cpu(), ref, atol=2e-2, rtol=2e-2)
        for p, q in zip(r.parameters(), m.parameters()):
            torch.testing.assert_close(p.grad.float().cpu(), q.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_backward_under_autocast(path, kind, create_graph):
    """The gradients are float32 products there too."""
    m, x = kind(6, 9).to("webgpu"), torch.randn(4, 5, 6, device="webgpu")

    def f(inside):
        with torch.autocast("webgpu", dtype=torch.bfloat16):
            y = m(x)[0].float().sum()
            if inside:
                return torch.autograd.grad(y, list(m.parameters()), create_graph=create_graph)
        return torch.autograd.grad(y, list(m.parameters()), create_graph=create_graph)
    for a, b in zip(f(True), f(False)):
        assert a.dtype == torch.float32
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_no_grad_modes(path):
    m, x = nn.LSTM(6, 9).to("webgpu"), torch.randn(4, 5, 6, device="webgpu")
    y = m(x)[0]
    with torch.no_grad():
        assert torch.equal(m(x)[0], y) and not m(x)[0].requires_grad
    with torch.inference_mode():
        assert torch.equal(m(x)[0], y)


def test_empty_batch():
    y, h = nn.GRU(6, 9).to("webgpu")(torch.empty(4, 0, 6, device="webgpu"))
    assert y.shape == (4, 0, 9) and h.shape == (1, 0, 9)


def test_inplace_after_forward(path):
    m, x = nn.LSTM(4, 5).to("webgpu"), torch.randn(3, 2, 4, device="webgpu")
    y = m(x)[0]
    with torch.no_grad():
        m.weight_hh_l0.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()
    # Changing the output is fine, as with the composite implementation.
    m(x)[0].sum().backward()
    g = m.weight_hh_l0.grad.clone()
    m.zero_grad()
    m(x)[0].mul_(2).sum().backward()
    torch.testing.assert_close(m.weight_hh_l0.grad, g * 2)


def test_functorch(path):
    """Transforms work (through the composite implementation), and don't
    disable the layer kernels afterwards."""
    from torch.func import functional_call, grad
    m, x = nn.LSTM(4, 5).to("webgpu"), torch.randn(3, 2, 4, device="webgpu")
    p = dict(m.named_parameters())
    g = grad(lambda q: functional_call(m, q, (x,))[0].sum())(p)
    ran = kernels(lambda: m(x)[0].sum().backward())
    for n, q in p.items():
        torch.testing.assert_close(g[n], q.grad)
    assert ran is None or ran == names(path)


def test_projection_uses_cells(path):
    compare(nn.LSTM(6, 9, proj_size=4), torch.randn(4, 5, 6), expect={"lstm_cell", "lstm_cell_backward"})


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU])
def test_compiled_training(path, kind):
    m = kind(6, 9, num_layers=2, bidirectional=True)
    x = torch.randn(4, 5, 6)
    c = copy.deepcopy(m).to("webgpu")
    f = torch.compile(lambda y: c(y)[0].sin())

    def step():
        c.zero_grad()
        f(x.to("webgpu")).sum().backward()
    step()
    ran = kernels(step)
    assert ran is None or ran == names(path)
    m(x)[0].sin().sum().backward()
    for a, b in zip(c.parameters(), m.parameters()):
        torch.testing.assert_close(a.grad.cpu(), b.grad, atol=1e-4, rtol=1e-3)
    y = torch.randn(7, 3, 6)  # other sizes
    torch.testing.assert_close(f(y.to("webgpu")).cpu(), m(y)[0].sin(), atol=1e-5, rtol=1e-4)


def test_path_by_size():
    """Small states walk the sequence in one dispatch, large ones don't."""
    for hidden, name in ((32, "rnn_sequence"), (512, "rnn_step")):
        m = nn.LSTM(4, hidden).to("webgpu")
        ran = kernels(lambda: m(torch.randn(3, 2, 4, device="webgpu")))
        assert ran is None or ran == {name}
