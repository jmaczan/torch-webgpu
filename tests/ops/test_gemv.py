"""Decode-size matrix products (GEMV paths) and torch.ops.webgpu.multi_linear
vs CPU: row counts 1..16, biases, batches, unaligned / offset / strided
operands (which must take the generic path and still be right)."""

import pytest
import torch
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

D = "webgpu"
pytestmark = pytest.mark.no_fallback


def close(a, e, tol=2e-4):
    torch.testing.assert_close(a.cpu(), e, atol=tol, rtol=tol)


@pytest.mark.parametrize("M", [1, 2, 3, 8, 16, 17])
@pytest.mark.parametrize("N,K", [(1, 4), (3, 8), (128, 896), (896, 896), (37, 1028), (1000, 4), (5, 4096), (7, 6)])
@pytest.mark.parametrize("bias", [False, True])
def test_linear(M, N, K, bias):
    torch.manual_seed(M * N + K)
    x, w = torch.randn(M, K), torch.randn(N, K)
    b = torch.randn(N) if bias else None
    out = F.linear(x.to(D), w.to(D), None if b is None else b.to(D))
    close(out, F.linear(x, w, b), 1e-3)


@pytest.mark.parametrize("B", [1, 3])
def test_batched_and_strided(B):
    torch.manual_seed(B)
    x, w = torch.randn(B, 2, 64), torch.randn(48, 64)
    close(F.linear(x.to(D), w.to(D)), F.linear(x, w))
    # x @ W (weight contiguous along N), transposed activations
    wt = torch.randn(64, 48)
    close(x.to(D) @ wt.to(D), x @ wt)
    xt = torch.randn(B, 64, 2).transpose(1, 2)
    close(xt.to(D) @ wt.to(D), xt @ wt)


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_unaligned_views(offset):
    """Weights / inputs starting at element offsets that break 16-byte
    alignment fall back to the scalar kernel."""
    w = torch.randn(64, 140)
    x = torch.randn(3, 140)
    wd, xd = w.to(D), x.to(D)
    close(xd[:, offset:offset + 128] @ wd[:, offset:offset + 128].t(), x[:, offset:offset + 128] @ w[:, offset:offset + 128].t())


def test_alpha_beta():
    x, w, b = torch.randn(2, 32), torch.randn(16, 32), torch.randn(16)
    close(torch.addmm(b.to(D), x.to(D), w.t().to(D), beta=0.5, alpha=-2.0), torch.addmm(b, x, w.t(), beta=0.5, alpha=-2.0))


def test_half_inputs():
    x, w = torch.randn(1, 256).half(), torch.randn(64, 256).half()
    close(F.linear(x.to(D), w.to(D)).float(), F.linear(x.float(), w.float()), 2e-2)


def _half_ref(x, w, b, dtype):
    # CPU half linears accumulate in float32 and round once.
    return F.linear(x.float(), w.float(), None if b is None else b.float()).to(dtype).float()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 3, 16])
@pytest.mark.parametrize("N,K", [(7, 8), (37, 1032), (896, 896), (5, 24), (3, 12)])
@pytest.mark.parametrize("bias", [False, True])
def test_linear_half(dtype, M, N, K, bias):
    """Half-precision weights: vectorized GEMV (8 elements per load; K % 8
    != 0 takes the scalar kernel), odd N exercises sub-word output stores."""
    torch.manual_seed(M * N + K)
    x, w = torch.randn(M, K).to(dtype), torch.randn(N, K).to(dtype)
    b = torch.randn(N).to(dtype) if bias else None
    out = F.linear(x.to(D), w.to(D), None if b is None else b.to(D))
    assert out.dtype == dtype
    close(out.float(), _half_ref(x, w, b, dtype), 2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 4, 8])
def test_linear_half_offsets(dtype, offset):
    """Views starting off a 16-byte boundary take the scalar kernel."""
    w, x = torch.randn(33, 140).to(dtype), torch.randn(2, 140).to(dtype)
    wd, xd = w.to(D), x.to(D)
    s = slice(offset, offset + 128)
    close((xd[:, s] @ wd[:, s].t()).float(), _half_ref(x[:, s], w[:, s], None, dtype), 2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 5])
def test_multi_linear_half(dtype, M):
    torch.manual_seed(M)
    K = 64
    x = torch.randn(M, K).to(dtype)
    ws = [torch.randn(n, K).to(dtype) for n in (33, 16, 7)]
    bs = [torch.randn(33).to(dtype), None, torch.randn(7).to(dtype)]
    ref = torch.cat([_half_ref(x, w, b, dtype) for w, b in zip(ws, bs)], -1)
    out = torch.ops.webgpu.multi_linear(x.to(D), [w.to(D) for w in ws], [None if b is None else b.to(D) for b in bs])
    assert out.dtype == dtype
    close(out.float(), ref, 2e-2)


MULTI_CASES = [
    ([896, 128, 128], 896, [True, True, True]),
    ([4864, 4864], 896, [False, False]),
    ([3, 5], 4, [True, False]),
    ([7], 12, [False]),
    ([16, 16, 16, 16], 32, [False] * 4),
    ([10, 20, 30, 40], 64, [True] * 4),   # 2 + 4 + 4 bindings > 8 on minimum-limit devices
    ([6, 6], 10, [False, False]),          # K not a multiple of 4: generic path
]


@pytest.mark.parametrize("M", [1, 4, 16, 20])
@pytest.mark.parametrize("case", MULTI_CASES, ids=str)
def test_multi_linear(M, case):
    Ns, K, has_bias = case
    torch.manual_seed(K + M)
    x = torch.randn(M, K)
    ws = [torch.randn(n, K) for n in Ns]
    bs = [torch.randn(n) if hb else None for n, hb in zip(Ns, has_bias)]
    ref = torch.cat([F.linear(x, w, b) for w, b in zip(ws, bs)], -1)
    out = torch.ops.webgpu.multi_linear(x.to(D), [w.to(D) for w in ws], [None if b is None else b.to(D) for b in bs])
    assert out.shape == ref.shape
    close(out, ref, 1e-3)


def test_multi_linear_aliased_and_views():
    """Weights that are views of one buffer (and an input sharing it)."""
    big = torch.randn(64, 32)
    d = big.to(D)
    x = torch.randn(2, 32)
    ref = torch.cat([x @ big[:16].t(), x @ big[16:40].t()], -1)
    close(torch.ops.webgpu.multi_linear(x.to(D), [d[:16], d[16:40]], [None, None]), ref)
    # The input is a row of the same buffer.
    ref = torch.cat([big[60:62] @ big[:16].t(), big[60:62] @ big[16:40].t()], -1)
    close(torch.ops.webgpu.multi_linear(d[60:62], [d[:16], d[16:40]], [None, None]), ref)


def test_multi_linear_one_dispatch():
    if not torch.webgpu.profiler.is_supported():
        pytest.skip("no timestamp queries")
    x = torch.randn(1, 256, device=D)
    ws = [torch.randn(n, 256, device=D) for n in (256, 64, 64)]
    with torch.webgpu.profiler.profile() as p:
        torch.ops.webgpu.multi_linear(x, ws, [None, None, None])
    assert [r.name for r in p.records] == ["multi_gemv"]


@pytest.mark.parametrize("M", [1, 2, 4, 5])
@pytest.mark.parametrize("N,K", [(768, 768), (2304, 768), (3072, 768), (768, 3072), (6, 10), (64, 1), (4, 4), (50, 33)])
@pytest.mark.parametrize("bias", [False, True])
def test_conv1d_layout(M, N, K, bias):
    """x @ W with W contiguous along N (Hugging Face Conv1D: addmm(b, x, W))."""
    x, w, b = torch.randn(M, K), torch.randn(K, N), torch.randn(N)
    ref = torch.addmm(b, x, w) if bias else x @ w
    out = torch.addmm(b.to(D), x.to(D), w.to(D)) if bias else x.to(D) @ w.to(D)
    close(out, ref, 1e-3)


def test_conv1d_layout_views():
    """Column slices (unaligned starts) and batched weights."""
    w = torch.randn(64, 130)
    x = torch.randn(1, 64)
    wd = w.to(D)
    for start in range(4):
        close(x.to(D) @ wd[:, start:start + 120], x @ w[:, start:start + 120])
    wb, xb = torch.randn(3, 32, 48), torch.randn(3, 2, 32)
    close(torch.bmm(xb.to(D), wb.to(D)), torch.bmm(xb, wb))


def _rms_ref(a, b, nw, eps, ws, bs):
    h = a + b if b is not None else a
    hf = h.float()
    x = nw * (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)).to(a.dtype)
    return torch.cat([F.linear(x, w, bb) for w, bb in zip(ws, bs)], -1), h


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 4])
@pytest.mark.parametrize("K,Ns", [(64, [33, 7]), (896, [128]), (4864, [16])])  # (4864: f32 M=4 exceeds shared memory: reference path)
@pytest.mark.parametrize("residual", [False, True])
def test_rms_norm_multi_linear(dtype, M, K, Ns, residual):
    torch.manual_seed(K + M)
    a, b = torch.randn(M, K).to(dtype), torch.randn(M, K).to(dtype)
    nw = (torch.rand(K) + 0.5).to(dtype)
    ws = [(torch.randn(n, K) / K ** 0.5).to(dtype) for n in Ns]
    bs = [torch.randn(Ns[0]).to(dtype)] + [None] * (len(Ns) - 1)
    ref_y, ref_h = _rms_ref(a, b if residual else None, nw, 1e-6, ws, bs)
    y, h = torch.ops.webgpu.rms_norm_multi_linear(a.to(D), b.to(D) if residual else None, nw.to(D), 1e-6,
                                                  [w.to(D) for w in ws], [None if x is None else x.to(D) for x in bs])
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    close(y.float(), ref_y.float(), tol)
    if residual:
        assert torch.equal(h.cpu(), ref_h)  # the residual sum is exact
    else:
        assert h.numel() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 4])
@pytest.mark.parametrize("K", [64, 4864])
def test_silu_mul_multi_linear(dtype, M, K):
    torch.manual_seed(K + M)
    g, u = torch.randn(M, K).to(dtype), torch.randn(M, K).to(dtype)
    ws, bs = [(torch.randn(24, K) / K ** 0.5).to(dtype)], [None]
    x = F.silu(g.float()).to(dtype) * u
    ref = F.linear(x, ws[0])
    y = torch.ops.webgpu.silu_mul_multi_linear(g.to(D), u.to(D), [ws[0].to(D)], bs)
    close(y.float(), ref.float(), 1e-4 if dtype == torch.float32 else 2e-2)


def test_silu_mul_multi_linear_strided_rows():
    """Gate / up as column slices of one [M, 2K] tensor (how the fused gate /
    up projection hands them over)."""
    gu = torch.randn(2, 256)
    w = torch.randn(32, 128)
    ref = F.linear(F.silu(gu[:, :128]) * gu[:, 128:], w)
    d = gu.to(D)
    close(torch.ops.webgpu.silu_mul_multi_linear(d[:, :128], d[:, 128:], [w.to(D)], [None]), ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 3])
@pytest.mark.parametrize("N,K", [(2304, 768), (768, 3072), (12, 33), (6, 10)])
@pytest.mark.parametrize("bias", [False, True])
def test_conv1d_layout_half(dtype, M, N, K, bias):
    """x @ W with half-precision W contiguous along N (GPT-2 Conv1D in
    float16 / bfloat16): quads of columns loaded as vec2<u32>."""
    torch.manual_seed(M + N + K)
    x, w, b = torch.randn(M, K).to(dtype), torch.randn(K, N).to(dtype), torch.randn(N).to(dtype)
    ref = (torch.addmm(b.float(), x.float(), w.float()) if bias else x.float() @ w.float()).to(dtype).float()
    out = torch.addmm(b.to(D), x.to(D), w.to(D)) if bias else x.to(D) @ w.to(D)
    assert out.dtype == dtype
    close(out.float(), ref, 2e-2)
