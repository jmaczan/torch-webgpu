"""Keep nn.Module parameters (and weight tying) intact across webgpu moves.

``Module._apply`` (used by ``.to()``, ``.webgpu()``, ``.cpu()``, ``.half()``,
...) updates a Parameter in place via ``param.data = new`` only when
``TensorImpl::has_compatible_shallow_copy_type`` holds, whose list of dense
backends includes CUDA and MPS but not PrivateUse1. Otherwise it replaces the
Parameter with a new object, which silently unties shared weights (e.g. an
LM head tied to the embedding gets its own copy and training diverges) and
detaches optimizers created before the move.

For conversions involving webgpu tensors we use PyTorch's swap-tensors path
(``torch.__future__.set_swap_module_params_on_conversion``), which converts
Parameters in place, preserving object identity like CUDA does. If a swap is
impossible (e.g. a parameter with weakrefs), we fall back to the default path
and re-tie parameters that were shared before the move.
"""

from __future__ import annotations

import itertools
import threading

import torch

_state = threading.local()
_orig_apply = torch.nn.Module._apply


def _involves_webgpu(module: torch.nn.Module, fn) -> bool:
    if any(t.device.type == "webgpu" for t in itertools.chain(module.parameters(), module.buffers())):
        return True
    return _maps_to_webgpu(fn)


def _maps_to_webgpu(fn) -> bool:
    try:
        with torch.no_grad():
            out = fn(torch.empty(0))
        return isinstance(out, torch.Tensor) and out.device.type == "webgpu"
    except Exception:  # noqa: BLE001 - arbitrary user fns
        return False


def _shared_params(module: torch.nn.Module):
    """Groups of (module, name) slots holding the same Parameter object."""
    slots: dict[int, list[tuple[torch.nn.Module, str]]] = {}
    for m in module.modules():
        for name, p in m._parameters.items():
            if p is not None:
                slots.setdefault(id(p), []).append((m, name))
    return [v for v in slots.values() if len(v) > 1]


def _retie(groups) -> None:
    for group in groups:
        m0, n0 = group[0]
        p = m0._parameters[n0]
        for m, n in group[1:]:
            m._parameters[n] = p


def _move_lazy_params(module: torch.nn.Module, fn):
    """Moves the uninitialized parameters / buffers of lazy modules, which
    ``_apply`` would turn into ordinary ones, and hides them from it.
    Returns the slots to restore."""
    from torch.nn.parameter import is_lazy

    slots, seen = [], set()
    for m in module.modules():
        for store in (m._parameters, m._buffers):
            for name, p in store.items():
                if p is None or not is_lazy(p):
                    continue
                if id(p) not in seen:
                    seen.add(id(p))
                    probe = fn(torch.empty(0, dtype=p.dtype, device=p.device))
                    if probe.device != p.device or probe.dtype != p.dtype:
                        new = type(p)(requires_grad=p.requires_grad, device=probe.device, dtype=probe.dtype)
                        torch.utils.swap_tensors(p, new)
                slots.append((store, name, p))
    for store, name, _ in slots:
        store[name] = None
    return slots


def _apply(self, fn, recurse=True):
    if getattr(_state, "active", False) or torch.__future__.get_swap_module_params_on_conversion():
        return _orig_apply(self, fn, recurse)
    if not _involves_webgpu(self, fn):
        return _orig_apply(self, fn, recurse)
    lazy = _move_lazy_params(self, fn)
    groups = _shared_params(self)
    _state.active = True
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        try:
            return _orig_apply(self, fn, recurse)
        except RuntimeError as e:
            if "Couldn't swap" not in str(e):
                raise
        # Swapping impossible: convert the usual way, then restore sharing.
        torch.__future__.set_swap_module_params_on_conversion(False)
        result = _orig_apply(self, fn, recurse)
        _retie(groups)
        return result
    finally:
        torch.__future__.set_swap_module_params_on_conversion(False)
        _state.active = False
        for store, name, p in lazy:
            store[name] = p


def install() -> None:
    if torch.nn.Module._apply is not _apply:
        torch.nn.Module._apply = _apply


# nn.TransformerEncoder's inference fast path converts padded batches to
# nested tensors on any "supported" device, which includes the PrivateUse1
# backend; nested tensors have no webgpu kernels. The nested conversion only
# skips work on padding, so webgpu inputs take the regular (still fused,
# per-layer) path instead.
_orig_encoder_forward = torch.nn.TransformerEncoder.forward


def _encoder_forward(self, src, *args, **kwargs):
    if getattr(self, "use_nested_tensor", False) and isinstance(src, torch.Tensor) and src.device.type == "webgpu":
        self.use_nested_tensor = False
        try:
            return _orig_encoder_forward(self, src, *args, **kwargs)
        finally:
            self.use_nested_tensor = True
    return _orig_encoder_forward(self, src, *args, **kwargs)


torch.nn.TransformerEncoder.forward = _encoder_forward


# nn.DataParallel over one device only has to call the module (after moving
# the inputs); its scatter needs a CUDA build of PyTorch.
_orig_dp_forward = torch.nn.DataParallel.forward


def _dp_forward(self, *inputs, **kwargs):
    if len(self.device_ids) == 1 and self.src_device_obj.type == "webgpu":
        from torch.utils._pytree import tree_map_only

        inputs, kwargs = tree_map_only(torch.Tensor, lambda t: t.to(self.src_device_obj), (inputs, kwargs))
        return self.module(*inputs, **kwargs)
    return _orig_dp_forward(self, *inputs, **kwargs)


torch.nn.DataParallel.forward = _dp_forward


# Tensor.__dlpack_device__ compares with "privateuse1" and so doesn't know
# renamed backends, which breaks torch.from_dlpack(webgpu_tensor).
_orig_dlpack_device = torch.Tensor.__dlpack_device__


def _dlpack_device(self):
    if self.device.type == "webgpu":
        from torch.utils.dlpack import DLDeviceType

        return (DLDeviceType.kDLExtDev, 0)
    return _orig_dlpack_device(self)


torch.Tensor.__dlpack_device__ = _dlpack_device
