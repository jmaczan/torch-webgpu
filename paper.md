---
title: 'torch-webgpu: A Portable WebGPU Backend and TorchInductor Compiler for PyTorch'
tags:
  - Python
  - C++
  - PyTorch
  - WebGPU
  - WGSL
  - machine learning
  - GPU computing
authors:
  - name: Jędrzej Maczan
    orcid: 0000-0003-1741-6064
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, Poland
    index: 1
date: 26 December 2026
bibliography: paper.bib
---

# Summary

`torch-webgpu` is an open-source out-of-tree PyTorch backend and compiler that executes PyTorch tensors, models, and training loops on WebGPU-capable graphics hardware. Importing the package registers `device="webgpu"` through PyTorch's `PrivateUse1` extension mechanism, exposes a `torch.webgpu` device module aligned with `torch.cuda` and `torch.accelerator`, and plugs a WebGPU Shading Language (WGSL) code generator directly into `torch.compile` via TorchInductor. Behind a single Python interface, operations compile to WGSL compute shaders executed through Google Dawn across Vulkan, Metal, Direct3D 12, and OpenGL ES. Researchers can move existing PyTorch inference and training code (including models from Hugging Face `transformers`, `diffusers`, `timm`, `accelerate`, and PyTorch Lightning) onto heterogeneous desktop, laptop, and edge GPUs without rewriting models or exporting them to an external runtime format.

# Statement of need

PyTorch [@paszke2019pytorch; @ansel2024pytorch2] anchors a large share of modern machine learning research, yet its GPU support remains fragmented by vendor and operating system. High-coverage execution centers on NVIDIA CUDA and Apple Metal (MPS), leaving researchers who work on mixed Linux/Windows workstations, integrated GPUs, non-NVIDIA discrete GPUs, or heterogeneous edge testbeds with limited options: fall back to the CPU, maintain vendor-specific builds, or export models out of PyTorch entirely.

WebGPU [@webgpu2024] and its shading language WGSL [@wgsl2026] offer a standardized, cross-vendor compute abstraction backed by native drivers (Vulkan, Metal, D3D12, and OpenGL ES compatibility mode) as well as all major web browsers. For researchers studying portable inference, GPU compiler design, or cross-vendor performance characteristics, running real PyTorch workloads directly on WebGPU removes an entire layer of translation noise. Exporting a model to an inference-only engine breaks eager debugging, custom Python modules, automatic differentiation, optimizers, and mixed-precision training loops. `torch-webgpu` addresses this need by making WebGPU a first-class PyTorch device for both eager execution and `torch.compile` graph compilation, paired with GPU timestamp profiling and strict differential testing against PyTorch's CPU reference.

# State of the field

Existing tools sit on one side or the other of the PyTorch–WebGPU divide. Within PyTorch, first-party GPU backends target vendor ecosystems (CUDA, ROCm, MPS, XPU), while out-of-tree `PrivateUse1` extensions such as Huawei Ascend's `torch_npu` [@ascend2024] target proprietary accelerators rather than a portable cross-vendor graphics API. PyTorch's built-in Vulkan support focuses on mobile inference rather than general eager training and TorchInductor compilation.

On the WebGPU side, TensorFlow.js [@smilkov2019tensorflowjs] executes JavaScript models in browsers, ONNX Runtime Web [@onnxruntime] runs exported ONNX graphs, and MLC-LLM [@mlcllm] compiles selected large language models through Apache TVM [@chen2018tvm]. Burn [@burn] provides a cross-platform Rust deep learning framework targeting `wgpu`, but lives outside the Python/PyTorch ecosystem. None of these tools let a researcher keep an unmodified PyTorch model, use PyTorch autograd and optimizers, and compile arbitrary FX graphs to WGSL through `torch.compile`.

We considered contributing to an existing WebGPU inference runtime or proposing an in-tree PyTorch backend directly. Inference runtimes such as ONNX Runtime Web and MLC-LLM are architected around static exported graphs rather than PyTorch's dynamic dispatcher and autograd engine, so adding native eager training and TorchInductor lowering there would duplicate PyTorch's core stack. Conversely, an out-of-tree `PrivateUse1` package is PyTorch's recommended path for developing and maturing a new device backend independently of upstream release cycles, while leaving upstream integration open once operator coverage, CI across all desktop platforms, and performance stabilize.

# Software design

`torch-webgpu` pairs a C++ runtime and eager kernel library (`csrc/`) with a Python device module and TorchInductor WGSL backend (`python/torch_webgpu/`), linked against Google Dawn [@dawn2024] (\autoref{fig:architecture}). Several design choices stem directly from constraints in the WebGPU specification and GPU driver behavior.

![System architecture of `torch-webgpu`. Both the C++ `PrivateUse1` eager dispatcher and the Python TorchInductor WGSL compiler share a thread-safe WebGPU runtime core targeting Google Dawn across Vulkan, Metal, D3D12, and OpenGL ES.\label{fig:architecture}](paper/fig_architecture.pdf){ width=100% }

**Virtual-address caching allocator.** WebGPU buffers do not expose raw device pointers, whereas PyTorch storages, views, `from_blob`, and DLPack expect integer addresses. Each `wgpu::Buffer` allocation is assigned a unique, never-reused virtual address range `[va, va + capacity)` in a registry, allowing any interior pointer to resolve back to its buffer and byte offset without ever dereferencing it. Freed buffers return to a size-bucketed pool without explicit synchronization fences because WebGPU queues execute commands in submission order. On allocation failure, the allocator flushes cached buffers, retries, and raises `torch.OutOfMemoryError` while keeping the device usable.

**Batched command stream, windowed bindings, and async errors.** Submitting every tensor operation individually incurs severe host and driver overhead. A global thread-safe `Stream` records up to `TORCH_WEBGPU_MAX_BATCH` dispatches (default 128) into a single compute pass, packing kernel uniforms into a per-batch arena uploaded before submission, and flushes early every `TORCH_WEBGPU_MIN_BATCH` dispatches (default 16) when the GPU is idle to reduce single-step latency. Because WebGPU forbids binding the same buffer twice when either binding is writable, `BindingSet` merges aliased tensors into a single binding and binds only the accessed byte *window* rather than the full allocation, so tensors larger than `maxStorageBufferBindingSize` (128 MiB on spec-minimum devices) execute transparently. Out-of-bounds indexing and invalid sampling parameters set bits in a device-side atomic error flag checked at synchronization points, while `torch.webgpu.profiler` uses WebGPU timestamp queries to report per-dispatch GPU microseconds.

**Dtype-generic WGSL kernels and CPU fallback.** All tensor buffers are bound as `array<u32>` (or `array<atomic<u32>>` for sub-word writes and atomics), with generated load/store helpers handling 8-, 16-, 32-, and 64-bit layouts. Half-precision floats (`float16`, `bfloat16`) compute in `float32` ("opmath"), `int64` is emulated exactly with two 32-bit words, and `complex64` is computed natively. Because GPU drivers compile shaders with fast-math, kernels preserve PyTorch NaN/Inf semantics by passing special constants through uniforms and keeping sensitive divisions opaque to the shader optimizer. Specialized kernels cover tiled GEMM, vectorized GEMVs, split-K convolutions, register-tiled flash and split-key decode attention, whole-sequence RNNs, FFTs, linear algebra factorizations, sparse formats (COO/CSR/CSC/BSR/BSC), quantization-aware training, and fused optimizers. Operations lacking native kernels, as well as `float64` and `complex128` compute (which WebGPU hardware lacks), run via a boxed CPU fallback that warns once per operator (or raises under `TORCH_WEBGPU_DISABLE_CPU_FALLBACK=1`). Against PyTorch 2.15, `torch-webgpu` registers native `PrivateUse1` kernels for 550 of 686 CPU-dispatched ATen operators (80.2%; \autoref{fig:evaluation}a), with most remaining entries consisting of CPU-specific quantized, MKL-DNN, nested-tensor, or `.out` overload variants.

![Quantitative evaluation of `torch-webgpu`. (a) Native `PrivateUse1` WebGPU kernel coverage across PyTorch 2.15 CPU-dispatched ATen operators (550/686 = 80.2%; 7 quantization-aware training fake-quantize ops are included in Neural net & QAT). (b) Deterministic GPU dispatches per transformer layer during single-token static-cache `bfloat16` decoding across five Hugging Face language models with zero CPU fallbacks, comparing eager execution, Inductor WGSL fusion alone, and full `torch.compile` with WebGPU FX passes.\label{fig:evaluation}](paper/fig_evaluation.pdf){ width=100% }

**TorchInductor WGSL compiler.** For `torch.compile`, `torch-webgpu` registers `WGSLScheduling`, a custom Python wrapper code generator, and post-grad FX passes. Pointwise chains, reductions, normalizations, and Philox random number generation fuse into single WGSL shaders; unused math-library helpers are stripped before Dawn compiles pipelines asynchronously on worker threads, and binding variants specialize automatically when runtime inputs alias. During lowering, graph nodes that would exceed the adapter's storage-buffer limit realize their largest inputs early, while small kernels fuse horizontally. Three WebGPU-specific FX passes target decode-time dispatch overhead: `strip_repeat_kv` eliminates key/value copies before grouped-query attention, `fuse_parallel_linears` merges projections sharing an activation into one multi-weight GEMV, and `fuse_gemv_prologues` folds RMSNorm (with residual addition) and SwiGLU into the following GEMV. Across five cached Hugging Face causal language models [@wolf2020transformers] in `bfloat16` with static KV caches and zero CPU fallbacks, `torch.compile` reduces GPU dispatches per layer by 1.4× to 6.0×, cutting SmolLM2-135M from 48.9 to 8.2 dispatches per layer (1,468 to 246 per step; \autoref{fig:evaluation}b).

**Testing and portability.** Correctness is verified differentially against PyTorch's CPU implementation across all 703 PyTorch OpInfo entries (eager forward, input gradients, and `torch.compile`), a seeded compiler fuzzer, 34 C++ gtest suites, spec-minimum limit runs (`TORCH_WEBGPU_LIMITS=default`), and GitHub Actions CI running Vulkan (Mesa lavapipe) and OpenGL ES compatibility mode (llvmpipe) across PyTorch 2.15 and 2.16.

# Research impact statement

`torch-webgpu` has already served as the experimental foundation for three peer-reviewed and preprint research studies on portable GPU computing. First, it enabled an empirical characterization of WebGPU dispatch overhead for LLM inference across four GPU vendors, three native backends, and three browsers [@maczan2026webgpu]. Second, controlled kernel-fusion experiments built on `torch-webgpu` demonstrated that dispatch count, rather than kernel arithmetic quality, is the primary performance bottleneck in single-stream WebGPU LLM decoding, work presented at the COLM 2026 MOSS and Efficient Reasoning workshops [@maczan2026dispatch]. Third, `torch-webgpu` underpinned a study on distributing PyTorch inference across heterogeneous edge devices presented at DAI '26 in Hong Kong and slated for ACM proceedings [@maczan2026dai].

Beyond these studies, the package is distributed on PyPI (`torch-webgpu`) with prebuilt wheels and integrates with widely used research libraries (`transformers`, `accelerate`, `peft`, `diffusers`, `timm`, `torchvision`, `torchmetrics`, and Lightning). Differential surveys verify token-exact greedy generation against the CPU across 15 causal language model families and matching forward/backward outputs across hundreds of Hugging Face model classes, providing an open, reproducible testbed for WebGPU ML compiler research.

# AI usage disclosure

The initial runtime, compiler prototype, and core architecture of `torch-webgpu` were written manually by the author starting in October 2025. From January 2026 onward, generative AI coding assistants (Anthropic Claude models) were used to accelerate implementation of operator kernels, WGSL shaders, optimization passes, documentation, and unit tests. An AI assistant (Google Gemini) was also used to assist with drafting and editing this manuscript and generating the figure plotting scripts. All architectural decisions, benchmark measurements, differential correctness checks against PyTorch CPU, and final review of both code and manuscript were performed and validated by the author.

# Acknowledgements

The author thanks the PyTorch team for documentation on `PrivateUse1` out-of-tree backends and TorchInductor; the W3C GPU for the Web Working Group and the Google Dawn contributors for WebGPU and WGSL; Elie Michel for the *Learn WebGPU* C++ guide [@michel2024]; and the Huawei Ascend PyTorch team [@ascend2024] for providing a public reference implementation of a `PrivateUse1` backend.

# References
