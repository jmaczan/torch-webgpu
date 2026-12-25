"""torch_webgpu: a WebGPU backend for PyTorch.

Importing this package registers the ``webgpu`` device::

    import torch, torch_webgpu
    x = torch.randn(3, device="webgpu")
"""

import os
import sys

import torch

# On Windows, add the bundled Dawn directory to the DLL search path.
if sys.platform == "win32":
    _libs_dir = os.path.join(os.path.dirname(__file__), "libs")
    if os.path.isdir(_libs_dir):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_libs_dir)
        os.environ["PATH"] = _libs_dir + os.pathsep + os.environ.get("PATH", "")


def _check_torch_version() -> None:
    # The extension fails to load (undefined symbols), or worse, with a
    # PyTorch other than the one it was compiled against.
    try:
        from ._build_info import TORCH_MINOR
    except ImportError:
        return
    if ".".join(torch.__version__.split(".")[:2]) != TORCH_MINOR:
        raise ImportError(
            f"this build of torch_webgpu needs PyTorch {TORCH_MINOR}.x, but PyTorch {torch.__version__} is installed. "
            f'Run `pip install "torch=={TORCH_MINOR}.*"`, or rebuild torch_webgpu from source.'
        )


_check_torch_version()

from . import _C  # noqa: E402
from . import webgpu  # noqa: E402

try:
    from importlib.metadata import version as _version

    __version__ = _version("torch-webgpu")
except Exception:  # noqa: BLE001 - running from a source tree
    __version__ = "0+unknown"

if torch._C._get_privateuse1_backend_name() != "webgpu":
    torch.utils.rename_privateuse1_backend("webgpu")
    torch._register_device_module("webgpu", webgpu)
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True,
        for_module=True,
        for_storage=True,
        for_packed_sequence=True,
    )


def _patch_tensor_printing():
    # Printing formats values in float64, which WebGPU hardware lacks; doing it
    # on the CPU avoids per-op CPU fallbacks (and their warnings) and prints
    # exactly what a CPU tensor would. Only summarized data reaches this.
    import torch._tensor_str as ts

    orig = getattr(ts, "tensor_totype", None)
    if orig is None or getattr(orig, "_webgpu_patched", False):
        return

    def tensor_totype(t):
        if t.device.type == "webgpu":
            t = t.cpu()
        return orig(t)

    tensor_totype._webgpu_patched = True
    ts.tensor_totype = tensor_totype


_patch_tensor_printing()

from . import _module_patch  # noqa: E402

_module_patch.install()

from .compiler.webgpu_compiler import webgpu_backend  # noqa: F401 E402
from . import _inductor  # noqa: E402

_inductor.register()


def _shutdown_at_exit() -> None:
    # Finish submitted GPU work and destroy the device before the process
    # unloads the GPU driver. The driver has threads of its own (NVIDIA's
    # recompiles hot shaders in the background) that crash the process if
    # exit() destroys the driver's globals under them; destroying the device
    # stops them.
    if not _C._context_created() or _C._in_bad_fork():
        return
    for step in (_C._synchronize, _C._shutdown):
        try:
            step()
        except Exception:  # noqa: BLE001 - never fail interpreter shutdown
            pass


import atexit  # noqa: E402

atexit.register(_shutdown_at_exit)

__all__ = ["webgpu_backend", "webgpu"]
