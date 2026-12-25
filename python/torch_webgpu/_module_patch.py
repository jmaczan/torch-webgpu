"""Small fixes to PyTorch classes for the webgpu device: places that know
CUDA, or "privateuse1", but not a renamed PrivateUse1 backend."""

from __future__ import annotations

import torch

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
