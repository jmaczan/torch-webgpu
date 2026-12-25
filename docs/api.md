# API Reference

`import torch_webgpu` registers the `webgpu` device, the `torch.webgpu` module and the `torch.compile`
backend. See [Using device="webgpu"](guide/device.md) for how they are used.

## torch.webgpu

| Functions | Description |
|-----------|-------------|
| `is_available`, `device_count`, `current_device`, `get_device_name`, `get_device_properties` | The device |
| `synchronize`, `Stream`, `Event` | Wait for the GPU |
| `memory_allocated`, `max_memory_allocated`, `memory_reserved`, `max_memory_reserved`, `mem_get_info`, `memory_stats`, `empty_cache` | Memory |
| `manual_seed`, `get_rng_state`, `set_rng_state` | Random numbers |
| `profiler.profile` | GPU time of each kernel |

The device-independent `torch.accelerator`, `torch.Event`, `torch.Generator` and `torch.amp` work with it too.

## Internal APIs

!!! warning
    Internal APIs may change without notice.

### High-Level IR

```python
from torch_webgpu.compiler.high_ir import HighIROp, HighIRNode
```

Operations in the high-level intermediate representation.

### Low-Level IR

```python
from torch_webgpu.compiler.low_ir import LowIROp, LowIRNode
```

Operations in the low-level intermediate representation.

### Lowering

```python
from torch_webgpu.compiler.lowering import lowering, SHADER_TO_FUNC
```

Maps IR operations to actual PyTorch/WebGPU operations.

## C++ Extension

The C++ extension provides the core WebGPU operations:

```python
import torch_webgpu._C as _C
```

### torch.ops.webgpu

Registered operations accessible via `torch.ops.webgpu`:

| Operation | Description |
|-----------|-------------|
| `create_buffer` | Create a WebGPU buffer |
| `write_buffer` | Write data to a buffer |

## Environment Variables

See the table in the [README](https://github.com/jmaczan/torch-webgpu#configuration).
