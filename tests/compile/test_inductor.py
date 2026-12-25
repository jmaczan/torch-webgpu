"""torch.compile (Inductor) on webgpu: generated WGSL kernels vs CPU eager.

Covers pointwise / reduction codegen for every compute dtype class (float,
half types, int32, uint8, bool, exact int64), NaN semantics, indexing
(indirect loads, bounds errors, atomic accumulation), random numbers,
dynamic shapes, buffer aliasing, autograd + optimizer steps, and a small
transformer block.
"""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

D = "webgpu"


@pytest.fixture(autouse=True)
def fresh_dynamo(request):
    torch._dynamo.reset()
    before = set(torch_webgpu._C._fallback_ops())
    yield
    if not request.node.get_closest_marker("allow_fallback"):
        assert not set(torch_webgpu._C._fallback_ops()) - before, "unexpected CPU fallback"


def to_dev(a):
    return a.to(D) if isinstance(a, torch.Tensor) else a


def compare(fn, *args, tol=1e-4, dynamic=None):
    out = torch.compile(fn, dynamic=dynamic)(*map(to_dev, args))
    ref = fn(*args)
    outs = out if isinstance(out, (tuple, list)) else (out,)
    refs = ref if isinstance(ref, (tuple, list)) else (ref,)
    assert len(outs) == len(refs)
    for o, r in zip(outs, refs):
        assert o.device.type == "webgpu"
        assert o.dtype == r.dtype
        torch.testing.assert_close(o.cpu(), r, atol=tol, rtol=tol, equal_nan=True)


torch.manual_seed(0)
X = torch.randn(37, 129)
Y = torch.randn(37, 129)
W = torch.randn(129)
B = torch.randn(129)
I = torch.randint(-5, 5, (37, 129))
WITH_NAN = torch.where(torch.rand(37, 129) < 0.1, float("nan"), X)

FLOAT_CASES = {
    "pointwise": (lambda a, b: torch.sigmoid(a) * b.exp() - a.tanh(), (X, Y)),
    "transcendental": (lambda a: a.sin() + a.cos() + a.abs().log1p() + a.atan() + a.erf(), (X,)),
    "broadcast": (lambda a, w: a * w + 1, (X, W)),
    "transpose": (lambda a: a.t() * 2, (X,)),
    "sum": (lambda a: a.sum(1), (X,)),
    "sum_all": (lambda a: a.sum(), (X,)),
    "mean_dim0": (lambda a: a.mean(0), (X,)),
    "amax": (lambda a: a.amax(1), (X,)),
    "amin_dim0": (lambda a: a.amin(0), (X,)),
    "prod": (lambda a: (a * 0.1 + 1).prod(1), (X,)),
    "argmax": (lambda a: a.argmax(1), (X,)),
    "argmin_dim0": (lambda a: a.argmin(0), (X,)),
    "softmax": (lambda a: F.softmax(a, -1), (X,)),
    "log_softmax_dim0": (lambda a: F.log_softmax(a, 0), (X,)),
    "var_mean": (lambda a: torch.var_mean(a, 1), (X,)),
    "layer_norm": (lambda a, w, b: F.layer_norm(a, (129,), w, b), (X, W, B)),
    "rms_norm": (lambda a, w: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6) * w, (X, W)),
    "gelu": (lambda a: F.gelu(a) + F.gelu(a, approximate="tanh"), (X,)),
    "silu_mul": (lambda a, b: F.silu(a) * b, (X, Y)),
    "clamp_pow": (lambda a: a.clamp(-0.5, 0.5) + a.abs().pow(1.7), (X,)),
    "cat": (lambda a, b: torch.cat([a, b], 1) * 2, (X, Y)),
    "pad": (lambda a: F.pad(a, (2, 3, 1, 1), value=-1.0), (X,)),
    "where_inf": (lambda a: torch.where(a > 0, a, float("-inf")).amax(0), (X,)),
    "cross_entropy": (lambda a, t: F.cross_entropy(a, t), (X, torch.randint(0, 129, (37,)))),
    "big_sum": (lambda a: a.sum(), (torch.randn(3_000_000),)),
}


@pytest.mark.parametrize("name", list(FLOAT_CASES))
def test_float(name):
    fn, args = FLOAT_CASES[name]
    compare(fn, *args, tol=1e-3 if name == "big_sum" else 1e-4)


NAN_CASES = {
    "max_propagates": lambda a: a.amax(1),
    "min_propagates": lambda a: a.amin(0),
    "argmax_nan": lambda a: a.argmax(1),
    "maximum": lambda a: torch.maximum(a, a.flip(0)),
    "isnan_sum": lambda a: a.isnan().sum(1),
    "ne_self": lambda a: a != a,
    "nan_to_num": lambda a: a.nan_to_num(0.5),
    "sum_nan": lambda a: a.sum(1),
}


@pytest.mark.parametrize("name", list(NAN_CASES))
def test_nan_semantics(name):
    compare(NAN_CASES[name], WITH_NAN)


@pytest.mark.parametrize("pos", [0, 1, 2, 3, None])
@pytest.mark.parametrize("op", ["argmax", "argmin"])
def test_arg_reduction_nan_position(pos, op):
    """NaN wins arg reductions wherever it sits (it crosses lanes in the
    workgroup reduction; ordered comparisons with NaN must not decide)."""
    a = torch.tensor([1.0, 3.0, -2.0, 2.0])
    if pos is not None:
        a[pos] = float("nan")
    compare(lambda t: getattr(t, op)(), a, tol=0)
    compare(lambda t: getattr(t.repeat(70), op)(), a, tol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_types(dtype):
    a = X.to(dtype)
    compare(lambda t: (t * 2).relu().sum(1), a, tol=2e-2)
    compare(lambda t: F.softmax(t, -1), a, tol=2e-2)
    compare(lambda t: (t.float() * 3).to(dtype), a, tol=0)  # rounding to the narrow dtype


INT_CASES = {
    "int64_arith": (lambda a: (a * 3 + 7) // 2 - a % 3, (I,)),
    "int64_sum": (lambda a: a.sum(1), (I,)),
    "int64_large": (lambda a: a * (2**40) + 2**35, (I,)),
    "int64_max": (lambda a: a.amax(0), (I,)),
    "int32": (lambda a: (a.int() * a.int()).sum(1), (I,)),
    "int32_div": (lambda a: torch.div(a.int(), 3, rounding_mode="floor") + torch.div(a.int(), 3, rounding_mode="trunc"), (I,)),
    "uint8_wrap": (lambda a: a.to(torch.uint8) + 250, (I,)),
    "int8_wrap": (lambda a: a.to(torch.int8) * 40, (I,)),
    "bitwise": (lambda a: (a & 3) | (a ^ 5) | (a << 2), (I,)),
    "bool_logic": (lambda a, b: ((a > 0) & (b < 0)) | ~(a > 1), (X, Y)),
    "any": (lambda a: (a > 2).any(1), (X,)),
    "all": (lambda a: (a > -3).all(0), (X,)),
    "float_to_int": (lambda a: (a * 10).to(torch.int64) + (a * 10).int(), (X,)),
    "mixed": (lambda a: a.to(torch.int64) + 1.5, (X,)),
    "arange": (lambda a: a + torch.arange(129, device=a.device), (I,)),
}


@pytest.mark.parametrize("name", list(INT_CASES))
def test_integer(name):
    fn, args = INT_CASES[name]
    compare(fn, *args, tol=0)


def test_indexing():
    emb = torch.randn(50, 16)
    idx = torch.randint(-49, 50, (8, 9))
    compare(lambda e, i: F.embedding(i.abs(), e) * 2, emb, idx)
    compare(lambda e, i: e[i] + 1, emb, idx)  # negative indices wrap
    compare(lambda a, i: torch.gather(a, 1, i), X, torch.randint(0, 129, (37, 5)))


def test_index_out_of_bounds_raises():
    f = torch.compile(lambda e, i: e[i] + 1)
    with pytest.raises(IndexError):
        f(torch.randn(10, 4, device=D), torch.tensor([1, 12], device=D))
        torch.webgpu.synchronize()
    # The device stays usable.
    assert torch.equal((torch.ones(3, device=D) + 1).cpu(), torch.full((3,), 2.0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_atomic_accumulate(dtype):
    idx = torch.randint(0, 10, (1000,))
    vals = torch.randint(-3, 4, (1000,)).to(dtype)
    compare(lambda z, i, v: z.index_put((i,), v, accumulate=True), torch.zeros(10, dtype=dtype), idx, vals, tol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int32, torch.float32])
def test_atomic_accumulate_counts_exact(dtype):
    """Concurrent atomic adds lose no update, also for 16-bit types whose
    neighbours share a 32-bit word (compare-and-swap on the word)."""
    idx = torch.randint(0, 3, (600,))
    out = torch.compile(lambda z, i, v: z.index_put((i,), v, accumulate=True))(
        torch.zeros(4, dtype=dtype, device=D), idx.to(D), torch.ones(600, dtype=dtype, device=D))
    assert out.cpu().tolist() == torch.bincount(idx, minlength=4).to(dtype).tolist()


# Special values computed inside fused kernels. GPU drivers compile with
# fast-math; folding x / x -> 1, 0 / x -> 0, x - x -> 0 or arithmetic on
# visible NaN / Inf constants gives wrong results here.
SPECIAL_VALUE_CASES = {
    "x_div_x": lambda a: a / a,
    "x_div_0": lambda a: a / 0,
    "zero_div_x": lambda a: (a * 0) / a,
    "x_minus_x_inf": lambda a: (a + float("inf")) - (a + float("inf")),
    "sum_div_itself": lambda a: (a + 1) / (a + 1),
    "inf_times_x": lambda a: a * float("inf"),
    "reciprocal": lambda a: a.reciprocal(),
    "empty_mean": lambda a: a[:0].mean(),
    "sum_div_0": lambda a: a.sum() / 0,
    "neg_inf_max": lambda a: torch.full_like(a, float("-inf")).amax() + a,
}


@pytest.mark.parametrize("name", list(SPECIAL_VALUE_CASES))
def test_special_values(name):
    a = torch.tensor([0.0, -0.0, 1.0, -2.0, float("inf"), float("-inf"), float("nan")])
    compare(SPECIAL_VALUE_CASES[name], a)


@pytest.mark.allow_fallback
def test_float64_falls_back():
    """float64 has no WGSL type: those nodes run eagerly (CPU fallback)
    while the rest of the graph is still compiled."""
    x = torch.randn(5, 7)
    torch._dynamo.reset()
    out = torch.compile(lambda t: (torch.softmax(t, 1, dtype=torch.float64) + 1, t.exp() * 2))(x.to(D))
    torch.testing.assert_close(out[0].cpu(), torch.softmax(x, 1, dtype=torch.float64) + 1, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(out[1].cpu(), x.exp() * 2)


def test_random():
    def f(a):
        r = torch.rand_like(a)
        n = torch.randn_like(a)
        return torch.stack([r.min(), r.max(), r.mean(), n.mean(), n.std()])

    stats = torch.compile(f)(torch.empty(1_000_000, device=D)).cpu()
    assert stats[0] >= 0 and stats[1] < 1
    assert abs(stats[2] - 0.5) < 0.01 and abs(stats[3]) < 0.01 and abs(stats[4] - 1) < 0.01
    torch.manual_seed(1)
    a = torch.compile(lambda t: F.dropout(t, 0.5, training=True))(torch.ones(10000, device=D)).cpu()
    assert set(a.unique().tolist()) <= {0.0, 2.0} and abs((a == 0).float().mean() - 0.5) < 0.03


def test_dynamic_shapes():
    f = lambda a: F.softmax(a * 2, -1).sum(0)  # noqa: E731
    cf = torch.compile(f, dynamic=True)
    for n in (5, 17, 300):
        a = torch.randn(n, n + 3)
        torch.testing.assert_close(cf(a.to(D)).cpu(), f(a), atol=1e-5, rtol=1e-5)


def test_aliased_buffers():
    """Views of one storage passed as separate inputs, one of them mutated."""

    def f(a, b):
        a.add_(b)
        return a * 2

    base = torch.randn(64)
    dev = base.to(D)
    out = torch.compile(f)(dev[:32], dev[32:])
    ref_base = base.clone()
    ref = f(ref_base[:32], ref_base[32:])
    torch.testing.assert_close(out.cpu(), ref)
    torch.testing.assert_close(dev.cpu(), ref_base)


def test_training_step():
    torch.manual_seed(0)
    # No conv bias: before BatchNorm its gradient is pure rounding noise,
    # which Adam's first step (~ lr * sign(grad)) turns into +-lr updates.
    m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 10))
    mc = copy.deepcopy(m).to(D)
    x, t = torch.randn(4, 3, 8, 8), torch.randint(0, 10, (4,))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    optc = torch.optim.AdamW(mc.parameters(), lr=1e-2)

    def step(mod, o, x, t):
        o.zero_grad()
        loss = F.cross_entropy(mod(x), t)
        loss.backward()
        o.step()
        return loss

    cstep = torch.compile(step)
    for _ in range(3):
        l1 = step(m, opt, x, t)
        l2 = cstep(mc, optc, x.to(D), t.to(D))
        torch.testing.assert_close(l2.cpu(), l1, atol=1e-4, rtol=1e-4)
    for a, b in zip(m.parameters(), mc.parameters()):
        torch.testing.assert_close(b.cpu(), a, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mc[1].running_var.cpu(), m[1].running_var, atol=1e-5, rtol=1e-5)


def test_transformer_block():
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
    # (train mode: eval takes the _transformer_encoder_layer_fwd fast path,
    # which has no webgpu kernel yet)
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        ref = layer(x)
        out = torch.compile(copy.deepcopy(layer).to(D))(x.to(D))
    torch.testing.assert_close(out.cpu(), ref, atol=1e-4, rtol=1e-4)


def test_parallel_linears_fused():
    """Decode-size linears on one input (q / k / v, gate / up) run as one
    multi_gemv dispatch each, with the results unchanged."""

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = nn.Linear(64, 64), nn.Linear(64, 16), nn.Linear(64, 16)
            self.gate, self.up = nn.Linear(64, 128, bias=False), nn.Linear(64, 128, bias=False)
            self.down = nn.Linear(128, 64, bias=False)

        def forward(self, x):
            h = x * 2
            a = self.q(h) + self.k(h).repeat(1, 4) * self.v(h).repeat(1, 4)
            # (not `a + down(...)`: Inductor folds that residual into addmm's bias)
            return a * self.down(F.silu(self.gate(a)) * self.up(a))

    torch.manual_seed(0)
    m = Block()
    md = copy.deepcopy(m).to(D)
    cm = torch.compile(md)
    for rows in (1, 5):
        x = torch.randn(rows, 64)
        torch.testing.assert_close(cm(x.to(D)).cpu(), m(x), atol=1e-4, rtol=1e-4)
    if torch.webgpu.profiler.is_supported():
        with torch.webgpu.profiler.profile() as p:
            cm(torch.randn(1, 64, device=D))
        names = [r.name for r in p.records]
        # q / k / v, gate / up, and the down projection with SiLU * up fused in
        assert names.count("multi_gemv") == 3, names
        assert "gemv4" not in names, names


class _LlamaishBlock(nn.Module):
    """Pre-norm residual block as in Hugging Face Llama / Qwen (RMSNorm
    in float32, SwiGLU MLP)."""

    def __init__(self, d=64, inner=160):
        super().__init__()
        self.n1, self.n2 = nn.Parameter(torch.rand(d) + 0.5), nn.Parameter(torch.rand(d) + 0.5)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, 16)
        self.gate, self.up = nn.Linear(d, inner, bias=False), nn.Linear(d, inner, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    @staticmethod
    def norm(x, w):
        dt = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return w * x.to(dt)

    def forward(self, x, res):
        h = x + res
        n = self.norm(h, self.n1)
        h2 = h + self.q(n) + self.k(n).repeat(1, 1, 4)
        n = self.norm(h2, self.n2)
        return h2 + self.down(F.silu(self.gate(n)) * self.up(n))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_gemv_prologues_fused(dtype):
    """RMSNorm (of a residual sum) and SiLU * up computed inside the GEMVs
    that consume them: results unchanged (intermediates rounded as the
    unfused graph stores them), the norm / activation kernels gone."""
    torch.manual_seed(0)
    m = _LlamaishBlock().to(dtype)
    cm = torch.compile(copy.deepcopy(m).to(D))
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    for rows in (1, 3):
        x, res = torch.randn(1, rows, 64).to(dtype), torch.randn(1, rows, 64).to(dtype)
        with torch.no_grad():
            ref = m(x.float().to(dtype), res)
            out = cm(x.to(D), res.to(D))
        assert out.dtype == dtype
        torch.testing.assert_close(out.cpu().float(), ref.float(), atol=tol, rtol=tol)
    if torch.webgpu.profiler.is_supported():
        x, res = torch.randn(1, 1, 64, device=D).to(dtype), torch.randn(1, 1, 64, device=D).to(dtype)
        with torch.no_grad(), torch.webgpu.profiler.profile() as p:
            cm(x, res)
        names = [r.name for r in p.records]
        # q / k with the first norm, gate / up with the second, down with SiLU * up
        assert names.count("multi_gemv") == 3, names
        assert "gemv4" not in names, names


def test_gqa_repeat_kv_stripped():
    """Hugging Face's repeat_kv (expand + reshape of the KV cache before
    SDPA) is removed: the fused kernel reads the shared kv heads, so no
    per-token copy of the cache is made."""

    def repeat_kv(x, n):
        b, h, s, d = x.shape
        return x[:, :, None, :, :].expand(b, h, n, s, d).reshape(b, h * n, s, d)

    def attn(q, k, v, mask):
        return F.scaled_dot_product_attention(q, repeat_kv(k, 7), repeat_kv(v, 7), attn_mask=mask)

    q, k, v = torch.randn(1, 14, 1, 64), torch.randn(1, 2, 48, 64), torch.randn(1, 2, 48, 64)
    mask = torch.where(torch.rand(1, 1, 1, 48) > 0.3, 0.0, torch.finfo(torch.float32).min)
    mask[..., 0] = 0.0
    ref = attn(q, k, v, mask)
    ca = torch.compile(attn)
    args = [t.to(D) for t in (q, k, v, mask)]
    torch.testing.assert_close(ca(*args).cpu(), ref, atol=1e-4, rtol=1e-4)
    if torch.webgpu.profiler.is_supported():
        with torch.webgpu.profiler.profile() as p:
            ca(*args)
        assert [r.name for r in p.records] == ["attention_decode"], [r.name for r in p.records]


def test_atomic_accumulate_int64_carries():
    """64-bit atomic adds (two 32-bit atomics, carry from the low word) are
    exact under contention, also across the 2^32 boundary."""
    idx = torch.randint(0, 3, (5000,))
    v = torch.full((5000,), 2**31 + 7, dtype=torch.int64)
    v[::7] = -(2**33)
    compare(lambda z, i, v: z.index_put((i,), v, accumulate=True), torch.zeros(4, dtype=torch.int64), idx, v, tol=0)


def test_atomic_accumulate_bool():
    idx = torch.tensor([0, 2, 2, 5, 0])
    vals = torch.tensor([False, True, False, True, False])
    compare(lambda z, i, v: z.index_put((i,), v, accumulate=True), torch.zeros(8, dtype=torch.bool), idx, vals, tol=0)


def test_device_assert_raises():
    f = torch.compile(lambda t: F.one_hot(t, 3))
    torch.testing.assert_close(f(torch.tensor([0, 2, 1], device=D)).cpu(), F.one_hot(torch.tensor([0, 2, 1]), 3))
    with pytest.raises(RuntimeError, match="device-side assertion"):
        f(torch.tensor([0, 5], device=D))
        torch.webgpu.synchronize()
    assert torch.equal((torch.ones(2, device=D) * 3).cpu(), torch.full((2,), 3.0))


NARROW_INT_CASES = {
    "add": lambda a: (a + 100).long(),
    "mul": lambda a: (a * 50) // 3,
    "neg": lambda a: (-a).long(),
    "not": lambda a: (~a).long(),
    "sub": lambda a: (a - 120) > 0,
    "shift": lambda a: (a << 5).long(),
    "square": lambda a: (a * a).float(),
}


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16])
@pytest.mark.parametrize("name", list(NARROW_INT_CASES))
def test_narrow_ints_wrap_inside_kernel(name, dtype):
    """Narrow integers live in i32 registers: results read by the same kernel
    must have wrapped like stored ones."""
    a = torch.tensor([0, 1, 5, 40, 100, 127, -1, -128, 300, -32768, 32767]).to(dtype)
    compare(NARROW_INT_CASES[name], a, tol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16])
def test_atomic_accumulate_narrow_ints(dtype):
    idx = torch.randint(0, 5, (900,))
    vals = torch.randint(0, 100, (900,)).to(dtype)
    compare(lambda z, i, v: z.index_put((i,), v, accumulate=True), torch.ones(7, dtype=dtype), idx, vals, tol=0)


SIZE_VALUE_CASES = {
    "times_numel": lambda a, n: a + a.numel() * 1000000007,
    "square": lambda a, n: a + (n % 100003) * (n % 100003),
    "scale": lambda a, n: a * n,
    "compare": lambda a, n: a < n,
    "floordiv": lambda a, n: a + n // -3,
    "full": lambda a, n: torch.full_like(a, n),
    "arange": lambda a, n: torch.arange(n, n + 5, device=a.device),
    "arange_step": lambda a, n: torch.arange(5, device=a.device) * n,
    "to_float": lambda a, n: a.float() * (n * 1000003),
    "root": lambda a, n: a * (a.shape[0] ** -0.5 + n),
}


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("name", list(SIZE_VALUE_CASES))
def test_values_from_sizes_exact(name, dynamic):
    """Python numbers (arguments, sizes) that become tensor values don't go
    through 32-bit index arithmetic."""
    fn = SIZE_VALUE_CASES[name]
    cf = torch.compile(fn, dynamic=dynamic)
    for rows, n in ((5, 3), (6, 70000), (7, 5_000_000_000), (8, -7)):
        a = torch.arange(rows * 4).reshape(rows, 4)
        out, ref = cf(a.to(D), n).cpu(), fn(a, n)
        assert out.dtype == ref.dtype
        torch.testing.assert_close(out, ref, atol=0, rtol=1e-6 if ref.is_floating_point() else 0)


def test_loosely_bounded_symbolic_sizes():
    """Sizes like Min(7, s0) have no usable upper bound at compile time."""
    f = lambda a, i: a.index_select(0, (i.abs() % a.shape[0]).flatten()[:7])  # noqa: E731
    cf = torch.compile(f, dynamic=True)
    for n in (16, 5, 33):
        a, i = torch.randn(n, n), torch.randint(-9, 9, (n, 2))
        assert torch.equal(cf(a.to(D), i.to(D)).cpu(), f(a, i))


def test_cat_of_narrowed_cat():
    """A concatenation branch never taken indexes with a negative constant."""
    compare(lambda x: (x.to(torch.bfloat16), torch.cat([torch.cat([x * 2, x + 1], -1).narrow(-1, 0, 1), x], -1)),
            torch.randn(64), tol=1e-2)


@pytest.mark.parametrize("masked", [False, True])
def test_dynamic_attention_compiles_once(masked):
    """Choosing the attention kernel must not pin the sequence length."""

    def f(a):
        mask = torch.ones(a.shape[2], a.shape[2], dtype=torch.bool, device=a.device).tril() if masked else None
        return F.scaled_dot_product_attention(a, a, a, attn_mask=mask, is_causal=not masked)

    counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    cf = torch.compile(f, backend=counter, dynamic=True)
    for length in (9, 3, 17, 40, 2):
        a = torch.randn(2, 4, length, 32)
        torch.testing.assert_close(cf(a.to(D)).cpu(), f(a), atol=1e-4, rtol=1e-4)
    assert counter.frame_count == 1


def test_control_flow():
    """Branches and loop bodies are compiled as subgraphs."""

    def branch(a):
        return torch.cond(a.sum() > 0, lambda t: t.softmax(0) * 2, lambda t: t - 1, (a,))

    def loop(a):
        i = torch.zeros((), dtype=torch.long, device=a.device)
        return torch.while_loop(lambda i, t: i < 5, lambda i, t: (i + 1, t * 1.5 + i), (i, a))[1]

    a = torch.randn(6, 4)
    compare(branch, a.abs())
    compare(branch, -a.abs())
    compare(loop, a)


def test_ahead_of_time_compilation_error(tmp_path):
    """AOTInductor needs C++ launches; the error says what works instead."""
    m = nn.Linear(4, 4).to(D)
    x = torch.randn(2, 4, device=D)
    ep = torch.export.export(m, (x,))
    with pytest.raises(Exception, match="ahead of time.*torch.compile"):
        torch._inductor.aoti_compile_and_package(ep, package_path=str(tmp_path / "m.pt2"))
    torch.testing.assert_close(torch.compile(ep.module())(x), m(x))


@pytest.mark.parametrize("dynamic", [False, True])
def test_accumulate_after_reduction(dynamic):
    """A scatter fused behind a reduction over its own range adds once per
    element, also when nothing in it depends on the position."""

    def f(x, y):
        x.copy_(y)
        i = ((x - x.argmin(0, keepdim=True)) * 3).long().flatten().abs() % x.shape[0]
        z = x.clone()
        z.index_put_((i,), z[0].clone(), accumulate=True)
        return z

    x, y = torch.randn(8, 1), torch.tensor([1.03])
    out = torch.compile(f, dynamic=dynamic)(x.to(D), y.to(D))
    torch.testing.assert_close(out.cpu(), f(x, y))


def test_conv_beside_linear_dynamic():
    """The linear fusion passes skip products with symbolic sizes."""

    def f(x):
        y = F.conv1d(x.reshape(1, 1, -1), torch.ones(1, 1, 3, device=x.device), padding=1)
        return y @ x.expand(x.shape[1], -1).mT

    x = torch.randn(1, 9)
    compare(f, x, dynamic=True)


STORE_PAIR_CASES = {
    "scaled": lambda a, b, m: (a.clone(), torch.where(m, b * 3, a)),
    "negated": lambda a, b, m: (a.clone(), torch.where(m, -b, a)),
    "sum": lambda a, b, m: (a.clone(), torch.where(m, b + 1, a)),
    "other_side": lambda a, b, m: (a.clone(), torch.where(~m, a, b.exp())),
    "row": lambda a, b, m: (a.clone(), a.select_scatter(a.select(0, 0) * 3, 0, -1)),
    "alias": lambda a, b, m: (torch.cat([a, a]) + 0, a.select_scatter(a.select(0, 0) * 3, 0, -1)),
    "computed": lambda a, b, m: (a + b, torch.where(a + b > 0, b * 3, a + b)),
}


@pytest.mark.parametrize("name", list(STORE_PAIR_CASES))
def test_original_and_masked_update_stored_together(name):
    """Storing a value next to a masked update of it (a driver bug wrote the
    update to both)."""
    a, b = torch.randn(9, 7), torch.randn(9, 7)
    m = torch.arange(9)[:, None].expand(9, 7) // 3 == 2
    compare(STORE_PAIR_CASES[name], a, b, m)
