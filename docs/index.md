# torch-webgpu

**PyTorch compiler and WebGPU runtime, capable of running LLM inference**

![PyPI status](https://img.shields.io/pypi/status/torch-webgpu)
![License](https://img.shields.io/pypi/l/torch-webgpu)
![Python versions](https://img.shields.io/pypi/pyversions/torch-webgpu)
![PyPI version](https://img.shields.io/pypi/v/torch-webgpu)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)


## Use

`import torch_webgpu` registers a PyTorch device. Pass `device="webgpu"`, call `.to("webgpu")`, train, and
use `torch.compile`, as on any other device.

## Installation

```bash
pip install torch-webgpu
```

## Why WebGPU?

WebGPU is a modern graphics and compute API that:

- Runs almost everywhere - Windows, macOS, Linux
- Works in all major browsers (Chrome, Firefox, Safari, Edge)
- Provides a unified API across different GPU vendors
- I believe is the future of portable GPU computing

## Example: Tensor on WebGPU

```python
import torch
import torch_webgpu

# Use WebGPU as a device
x = torch.tensor([1.0, 2.0, 3.0], device="webgpu")
y = x * 2
print(y)  # tensor([2., 4., 6.], device='webgpu:0')
```

## Example: Run an LLM

```python
import torch
import torch_webgpu
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("webgpu")
inputs = tokenizer("The universe is", return_tensors="pt").to("webgpu")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=20)[0]))
```

## Get Started

Ready to try it? Head to the [Installation](getting-started/installation.md) guide.

## Cite

If you use this software, please cite it using [CITATION.cff](https://github.com/jmaczan/torch-webgpu/blob/main/CITATION.cff) or the BibTeX entry below:

```bibtex
@software{Maczan_torch-webgpu,
  author = {Maczan, Jędrzej},
  title = {{torch-webgpu: A Portable WebGPU Backend and TorchInductor Compiler for PyTorch}},
  url = {https://github.com/jmaczan/torch-webgpu},
  version = {0.1.0},
  year = {2026}
}
```
