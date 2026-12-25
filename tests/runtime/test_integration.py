"""What PyTorch itself and libraries expect of a device beyond its operators:
RNG in checkpointing, torch.accelerator, forks, running out of memory,
losing the device, moving modules."""

import os
import subprocess
import sys
import weakref

import pytest
import torch
import torch.nn as nn
import torch_webgpu  # noqa: F401
from torch.utils.checkpoint import checkpoint

D = "webgpu"


def run(code, env=None, timeout=120):
    return subprocess.run([sys.executable, "-c", "import torch, torch_webgpu\n" + code], capture_output=True, text=True,
                          timeout=timeout, env={**os.environ, **(env or {})})


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoint_replays_dropout(reentrant):
    """The recomputed forward must draw the same dropout mask; it silently
    didn't when PyTorch considered the device uninitialized."""
    x = torch.ones(4096, device=D, requires_grad=True)
    out = checkpoint(lambda t: nn.functional.dropout(t * t, 0.5, True), x, use_reentrant=reentrant)
    out.sum().backward()
    torch.testing.assert_close(x.grad, 2 * out.detach())  # d(m x^2) = 2 m x at x = 1


# ------------------------------------------------------------------- memory
def test_accelerator_memory_api():
    acc = torch.accelerator
    assert acc.current_accelerator().type == "webgpu"
    before = acc.memory_allocated()
    x = torch.zeros(1 << 20, device=D)
    assert acc.memory_allocated() - before >= x.nbytes
    assert acc.memory_allocated() == torch.webgpu.memory_allocated()
    assert acc.max_memory_allocated() >= acc.memory_allocated()
    acc.reset_peak_memory_stats()
    assert acc.max_memory_allocated() == acc.memory_allocated()
    assert torch.webgpu.max_memory_reserved() >= torch.webgpu.memory_reserved() >= torch.webgpu.memory_allocated()
    del x
    acc.empty_cache()
    assert acc.memory_allocated() <= before


def test_huge_allocation_is_out_of_memory():
    with pytest.raises(torch.OutOfMemoryError, match="webgpu out of memory"):
        torch.empty(1 << 45, device=D)
    assert (torch.ones(3, device=D) * 2).tolist() == [2, 2, 2]


def test_empty_cache_returns_memory():
    x = torch.empty(1 << 26, device=D)
    n = x.nbytes
    del x
    assert torch.webgpu.memory_reserved() >= n
    torch.webgpu.empty_cache()
    assert torch.webgpu.memory_reserved() - torch.webgpu.memory_allocated() < n


# ------------------------------------------------------------------- events
def test_timed_event():
    a, b = torch.Event(D, enable_timing=True), torch.Event(D, enable_timing=True)
    x = torch.rand(512, 512, device=D)
    a.record()
    for _ in range(20):
        x = x @ x / 512
    b.record()
    b.synchronize()
    assert a.query() and b.query()
    assert 0 < a.elapsed_time(b) < 60000


def test_legacy_autograd_profiler():
    with torch.autograd.profiler.profile(use_device=D) as prof:
        torch.ones(3, device=D).add(1)
    assert "aten::add" in prof.key_averages().table()


# ------------------------------------------------------------------ modules
def test_data_assignment_across_devices():
    p = nn.Parameter(torch.arange(4.0))
    p.data = p.data.to(D)
    assert p.is_webgpu
    assert (p * 2).tolist() == [0, 2, 4, 6]
    p.data = p.data.cpu()
    assert p.device.type == "cpu"


def test_module_moves_keep_parameters():
    """.to() with weak references to the parameters around, as optimizers and
    parametrizations leave them, and tied weights."""
    m = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    m[1].weight = m[0].weight
    params, refs = list(m.parameters()), [weakref.ref(p) for p in m.parameters()]
    m.to(D)
    assert m[0].weight is m[1].weight is params[0] is refs[0]()
    assert m[0].weight.is_webgpu
    m.cpu()
    assert m[0].weight is params[0] and params[0].device.type == "cpu"


def test_data_parallel_single_device():
    m = nn.Linear(3, 2).to(D)
    x = torch.randn(5, 3, device=D)
    assert torch.equal(nn.DataParallel(m)(x), m(x))


def test_forward_ad_zero_tensors():
    """jacfwd makes ZeroTensors, which need a factory on the device."""
    x = torch.arange(1.0, 4.0)
    f = lambda t: torch.stack([t.sum(), (t * t).prod()])  # noqa: E731
    torch.testing.assert_close(torch.func.jacfwd(f)(x.to(D)).cpu(), torch.func.jacfwd(f)(x))
    assert torch._efficientzerotensor((2, 3), device=D)._is_zerotensor()


def test_dlpack_between_webgpu_tensors():
    x = torch.arange(3.0, device=D)
    y = torch.from_dlpack(x)
    y += 1
    assert x.tolist() == [1, 2, 3]


# ---------------------------------------------------------------- processes
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork")
def test_fork_after_use():
    r = run("""
import os, sys
x = torch.ones(3, device="webgpu").cpu()
pid = os.fork()
if pid == 0:
    try:
        torch.ones(3, device="webgpu")
    except RuntimeError as e:
        sys.exit(7 if "spawn" in str(e) else 8)
    sys.exit(9)
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 7
print((torch.ones(3, device="webgpu") * 2).tolist())
""")
    assert r.returncode == 0, r.stderr[-800:]
    assert "[2.0, 2.0, 2.0]" in r.stdout


def test_device_loss():
    """Every read and synchronization says that the device is gone, and the process still exits."""
    r = run("""
x = torch.ones(3, device="webgpu")
torch_webgpu._C._lose_device()
for f in (x.cpu, torch.webgpu.synchronize, lambda: (x + 1).tolist(), x.sum().item):
    try:
        f()
    except RuntimeError as e:
        assert "device lost" in str(e), e
    else:
        raise AssertionError("no error")
print("done")
""")
    assert r.returncode == 0 and "done" in r.stdout, r.stderr[-800:]


def test_debug_mode_raises_at_the_call():
    r = run("""
x, i = torch.ones(3, device="webgpu"), torch.tensor([5], device="webgpu")
try:
    x[i]
except IndexError:
    print("at the call")
""", {"TORCH_WEBGPU_DEBUG": "1"})
    assert "at the call" in r.stdout, r.stderr[-800:]
