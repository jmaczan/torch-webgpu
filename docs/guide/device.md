# Using device="webgpu"

Importing `torch_webgpu` registers a PyTorch device called `webgpu`. It is used like `cuda` or `mps`,
and `torch.webgpu` has the functions `torch.cuda` has. There is one device, `webgpu:0`.

## Tensors and modules

```python
import torch
import torch_webgpu

x = torch.randn(3, 4, device="webgpu")   # create on the device
y = torch.ones(4).to("webgpu")           # or move there; .webgpu() is a shorthand
print((x @ y).cpu(), x.is_webgpu)

model = torch.nn.Linear(4, 2).to("webgpu")
model(x).sum().backward()                # autograd, optimizers, hooks work as usual

with torch.device("webgpu"):             # or torch.set_default_device("webgpu")
    model = torch.nn.Linear(4, 2)
```

## Data types

float32, float16, bfloat16, complex64, int64, int32, int16, int8, uint8 and bool. The half types are
stored in 16 bits and computed in float32. int64 is exact (emulated with 32-bit integers).

WebGPU has no 64-bit floats: float64 and complex128 tensors can be stored on the device, but their
operations run on the CPU, with a warning. Convert to float32 first where speed matters.

## Execution is asynchronous

Operations are recorded and submitted to the GPU in batches; reading a value (`.cpu()`, `.item()`,
`print`) waits for the result. To time something, wait before reading the clock:

```python
import time

torch.webgpu.synchronize()
start = time.perf_counter()
z = x @ x.T
torch.webgpu.synchronize()
print(time.perf_counter() - start)
```

Errors that only the GPU can detect, such as an index out of bounds, are raised at the next
synchronization, not by the operation that caused them. With `TORCH_WEBGPU_DEBUG=1` every kernel waits
for the GPU, so the error comes from the right line (and everything is slower):

```bash
TORCH_WEBGPU_DEBUG=1 python my_script.py
```

## Memory

```python
print(torch.webgpu.memory_allocated())      # bytes in live tensors
print(torch.webgpu.memory_reserved())       # plus freed memory kept for reuse
torch.webgpu.empty_cache()                  # give that back to the system
print(torch.webgpu.mem_get_info())          # (free, total), native Vulkan / Metal / D3D12 only
```

"Free" doesn't account for other programs, which WebGPU doesn't report. The same numbers are available
through `torch.accelerator`. When memory runs out, `torch.OutOfMemoryError` is raised, and the device
stays usable:

```python
try:
    x = torch.empty(1 << 45, device="webgpu")
except torch.OutOfMemoryError as e:
    print(e)
```

## Mixed precision

```python
opt = torch.optim.AdamW(model.parameters(), fused=True)
with torch.autocast("webgpu", dtype=torch.bfloat16):
    loss = model(torch.randn(8, 4, device="webgpu")).square().mean()
loss.backward()
opt.step()
```

For float16, scale the loss with `torch.amp.GradScaler("webgpu")`. It warns once that `reciprocal` runs
on the CPU: the scaler inverts its scale, one number, in float64.

## Random numbers

`torch.manual_seed` seeds the device too. `torch.Generator("webgpu")` creates a separate generator, and
`torch.webgpu.get_rng_state` / `set_rng_state` save and restore the default one. The numbers differ
from the CPU's for the same seed.

## Processes and threads

Threads can share the device. A process forked after the device was first used can't use it, and gets an
error saying so; start such processes with `spawn`:

```python
context = torch.multiprocessing.get_context("spawn")
```

Webgpu tensors can't be sent to another process: send `tensor.cpu()`. `DataLoader` workers are fine as
long as the dataset returns CPU tensors. `pin_memory=True` is accepted and does nothing.

## Not supported

- More than one device, and `torch.distributed` between devices.
- Quantized tensors (`torch.quantize_per_tensor`).
- Sharing memory with CUDA or NumPy: copy through the CPU. DLPack works between webgpu tensors.
