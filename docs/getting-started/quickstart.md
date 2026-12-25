# Quick Start

This guide will get you running PyTorch on WebGPU in 5 minutes.

## Basic Usage

### Import torch-webgpu

```python
import torch
import torch_webgpu  # This registers the WebGPU backend
```

### Create Tensors on WebGPU

```python
# Create directly on WebGPU
x = torch.tensor([1.0, 2.0, 3.0], device="webgpu")

# Or move existing tensors
y = torch.randn(3, 4)
y_webgpu = y.to("webgpu")
```

### Perform Operations

```python
# All standard operations work
a = torch.randn(3, 3, device="webgpu")
b = torch.randn(3, 3, device="webgpu")

c = a + b
d = torch.matmul(a, b)
e = torch.relu(c)
```

### Move Back to CPU

```python
result = e.to("cpu")
print(result.numpy())
```

## Train a Model

```python
model = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)).to("webgpu")
optimizer = torch.optim.AdamW(model.parameters())
images = torch.randn(32, 784, device="webgpu")
labels = torch.randint(0, 10, (32,), device="webgpu")

for step in range(10):
    loss = torch.nn.functional.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
print(loss.item())
```

## Using torch.compile

`torch.compile` fuses operations into fewer GPU kernels. The first call compiles, later ones are faster:

```python
compiled = torch.compile(model)
with torch.no_grad():
    print(compiled(images).shape)  # torch.Size([32, 10])
```

## Next Steps

- [Using device="webgpu"](../guide/device.md) - Dtypes, memory, errors, processes
- [With accelerate, Trainer, PEFT...](../guide/libraries.md)
- [Run Qwen LLM](../examples/qwen.md) - Run and compile a real LLM
- [Supported Ops](../guide/ops.md) - See what operations are available
- [torch.compile Guide](../guide/compile.md) - Learn more about the compiler
