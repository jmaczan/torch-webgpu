# Supported Operations

PyTorch's operations either have a native WebGPU kernel, are composed of ones that do, or run on the CPU
and copy the result back. Every operation in PyTorch's OpInfo database is tested against the CPU, forward
and backward, so the question is rarely whether something works but whether it is fast.

Native kernels cover elementwise math, reductions and scans, matrix products, convolutions, pooling,
normalization, attention, indexing, sorting, random sampling, losses, interpolation, padding, FFTs, linear
solves and factorizations, sparse tensors and the fused optimizers. To list what has none:

```bash
python scripts/op_coverage.py --missing
```

## CPU fallback

An operation without a native kernel, or one on float64 / complex128 tensors, runs on the CPU and warns the
first time:

```text
UserWarning: torch_webgpu: 'aten::rsqrt' runs on the CPU (Double is not supported by WebGPU hardware; use float32).
```

The copies make it slow in a hot loop. `TORCH_WEBGPU_DISABLE_CPU_FALLBACK=1` raises an error instead, which
shows where it happens; `TORCH_WEBGPU_FALLBACK_WARN=0` silences the warning.

## Missing an Op?

[Open an issue](https://github.com/jmaczan/torch-webgpu/issues) or [submit a PR](../development/contributing.md).
