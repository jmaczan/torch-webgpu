"""Graph patterns from real models that broke the compiler
(found with scripts/model_survey.py --compile)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

D = "webgpu"


def check(f, *args, tol=1e-6):
    ref = f(*args)
    out = torch.compile(f)(*(a.to(D) for a in args)).cpu()
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_masking_with_a_large_constant():
    """OpenAI GPT's attention mask: the driver regrouped x + -1e4 - max(x)."""
    w, b = torch.randn(4, 64, 64), torch.tril(torch.ones(64, 64))
    check(lambda w, b: F.softmax(w * b + -1e4 * (1 - b), -1), w, b)


def test_many_inputs_in_one_kernel():
    """CANINE concatenates eight embedding lookups: sixteen inputs."""
    tables = torch.randn(12, 50, 4)
    ids = torch.randint(0, 50, (12, 6))
    check(lambda t, i: torch.cat([F.embedding(a, w) for a, w in zip(i.unbind(), t.unbind())], -1), tables, ids)

    class M(nn.Module):
        def __init__(self, combine):
            super().__init__()
            self.combine = combine
            self.e = nn.ModuleList(nn.Embedding(50, 4) for _ in range(12))

        def forward(self, *ids):
            return self.combine([e(i) for e, i in zip(self.e, ids)])

    for combine in (lambda x: torch.cat(x[:8], -1), lambda x: torch.cat(x, -1), sum):
        m = M(combine)
        xs = [torch.randint(0, 50, (3, 6)) for _ in range(12)]
        ref = m(*xs).detach()
        out = torch.compile(m.to(D))(*(x.to(D) for x in xs))
        torch.testing.assert_close(out.detach().cpu(), ref)


def test_cpu_float64_scalar_input():
    s = torch.tensor(0.1, dtype=torch.float64)
    x = torch.randn(8, 5)
    out = torch.compile(lambda x, s: (x * s).relu() + 1)(x.to(D), s)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.cpu(), (x * s).relu() + 1)


def test_clamped_position_lookup():
    """ProphetNet: positions cumsum(mask) clamped, then an embedding lookup."""
    table = torch.randn(128, 32)

    def f(mask, table):
        pos = (torch.cumsum(mask, 1) * mask).long() + 1
        return F.embedding(pos.clamp(0, 127), table) + F.embedding((torch.arange(9, device=mask.device) + 1).clamp(0, 127), table)
    check(f, torch.ones(2, 9, dtype=torch.long), table)


def test_kernel_without_tensors():
    """A kernel that only checks an index binds nothing but the error flag."""
    k = torch.webgpu  # keep the device initialised
    k.synchronize()
    from torch_webgpu._inductor.runtime import WGSLKernelRunner
    r = WGSLKernelRunner("empty", "//@BUFFERS@\n@compute @workgroup_size(1)\nfn main() { if (P.k.x == 0u) { atomicStore(&err_flag[0], 1u); } }\n",
                         [], 0, 1, True)
    r([], [], 1)
    k.synchronize()
