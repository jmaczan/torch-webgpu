# API Reference

`import torch_webgpu` registers the `webgpu` device, the `torch.webgpu` module, and the `torch.compile`
TorchInductor WGSL backend. See [Using device="webgpu"](guide/device.md) and
[Using torch.compile](guide/compile.md) for usage details.

## `torch.webgpu`

| Functions / Classes | Description |
|---------------------|-------------|
| `is_available`, `is_initialized`, `init`, `device_count`, `current_device`, `set_device`, `device` | Device availability, selection, and context manager |
| `get_device_name`, `get_device_properties`, `get_device_capability` | Adapter info, WebGPU limits, features (`shader_f16`, `subgroups`), and supported dtypes |
| `synchronize`, `current_stream`, `default_stream`, `set_stream`, `stream`, `Stream`, `Event` | Synchronization, queue wrapper, and host-timed events |
| `memory_allocated`, `max_memory_allocated`, `memory_reserved`, `max_memory_reserved`, `mem_get_info`, `memory_stats`, `reset_peak_memory_stats`, `empty_cache` | Caching allocator statistics and cache release |
| `manual_seed`, `manual_seed_all`, `seed`, `seed_all`, `initial_seed`, `get_rng_state`, `set_rng_state`, `get_rng_state_all`, `set_rng_state_all` | Random number generator control |
| `get_amp_supported_dtype`, `is_bf16_supported` | Automatic mixed precision (`torch.autocast`) metadata |
| `profiler.is_supported`, `profiler.profile`, `profiler.KernelRecord` | Per-dispatch GPU kernel timing via WebGPU timestamp queries |

Device-independent PyTorch APIs (`torch.accelerator`, `torch.Event`, `torch.Generator("webgpu")`, and
`torch.amp`) also work with the `webgpu` device.

## Internal APIs

!!! warning
    Internal APIs may change without notice.

### TorchInductor WGSL Backend (`torch_webgpu._inductor`)

- `torch_webgpu._inductor.register()` registers `WebGPUInterface`, `WGSLScheduling`,
  `WebGPUWrapperCodegen`, `WebGPUChoices`, and the WebGPU post-grad FX passes
  (`strip_repeat_kv`, `fuse_parallel_linears`, `fuse_gemv_prologues`).
- `torch_webgpu._inductor.runtime.WGSLKernelRunner` compiles and launches generated WGSL kernels,
  stripping unused math helpers and specializing buffer-aliasing variants on demand.

### C++ Extension (`torch_webgpu._C`) and `torch.ops.webgpu`

The native C++ extension exposes runtime internals (`_device_info`, `_memory_stats`, `_runtime_stats`,
`_fallback_ops`, `_profiler_start`, `_profiler_stop`, `_wgsl_compile`, `_wgsl_run`, `_wgsl_launch`).

Custom operators registered under `torch.ops.webgpu`:

| Operation | Description |
|-----------|-------------|
| `multi_linear` | Fused multi-weight GEMV for decode-time linear layers sharing an input |
| `rms_norm_multi_linear` | Fused RMSNorm (with optional residual add) + multi-weight GEMV |
| `silu_mul_multi_linear` | Fused SwiGLU (`silu(gate) * up`) + multi-weight GEMV |
| `create_buffer`, `write_buffer` | Legacy low-level buffer helpers retained for `torch_webgpu.compiler.webgpu_backend` |

## Environment Variables

See the configuration table in the [README](https://github.com/jmaczan/torch-webgpu#configuration).
