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
  - name: University of Colorado Boulder, United States
    index: 1
    ror: 02ttsq026
date: 27 December 2026
bibliography: paper.bib
---

# Summary

`torch-webgpu` is an open-source backend and compiler that lets PyTorch run on graphics hardware supporting WebGPU. Once imported, the package adds `"webgpu"` as a standard PyTorch device alongside CPU and CUDA, exposes familiar device utilities under `torch.webgpu`, and connects `torch.compile` to a WebGPU Shading Language (WGSL) code generator built on TorchInductor. Behind this Python interface, tensor operations compile to WGSL compute shaders executed via Google Dawn across Vulkan, Metal, Direct3D 12, and OpenGL ES. Researchers can run existing PyTorch inference and training scripts, including models from Hugging Face `transformers`, `diffusers`, `timm`, `accelerate`, and PyTorch Lightning, on heterogeneous desktop, laptop, and edge GPUs without rewriting code or exporting to an external runtime format.

# Statement of need

PyTorch [@paszke2019pytorch; @ansel2024pytorch2] is the default environment for much of modern machine learning research, yet its GPU support remains tightly tied to specific vendors and operating systems. Full-featured acceleration centers on NVIDIA CUDA and Apple Metal. Researchers working on mixed Linux and Windows workstations, integrated graphics, AMD or Intel GPUs without specialized stacks, or heterogeneous edge testbeds often face an awkward choice: fall back to slow CPU execution, maintain separate vendor builds, or leave PyTorch altogether.

WebGPU [@webgpu2024] and WGSL [@wgsl2026] provide a standardized compute interface over Vulkan, Metal, Direct3D 12, OpenGL ES, and major web browsers. Until now, however, using WebGPU for machine learning usually required exporting a trained model to a separate inference engine. That export step breaks everyday research workflows: eager debugging, custom Python modules, automatic differentiation, optimizers, and mixed-precision training loops. `torch-webgpu` closes this gap by bringing WebGPU directly inside PyTorch, letting researchers train, fine-tune, profile, and compile unmodified models on `device="webgpu"` while checking correctness differentially against PyTorch's CPU implementation.

# State of the field

Existing frameworks typically address either PyTorch extensibility or WebGPU execution. Inside PyTorch, first-party GPU backends target vendor stacks (CUDA, ROCm, MPS, XPU), while out-of-tree `PrivateUse1` extensions like Huawei Ascend's `torch_npu` [@ascend2024] target proprietary accelerators rather than a portable graphics API. PyTorch's built-in Vulkan backend is scoped to mobile inference rather than eager training and TorchInductor compilation.

On the WebGPU side, TensorFlow.js [@smilkov2019tensorflowjs] targets browser JavaScript, ONNX Runtime Web [@onnxruntime] executes exported ONNX graphs, MLC-LLM [@mlcllm] compiles selected language models through Apache TVM [@chen2018tvm], and Burn [@burn] provides a Rust deep learning framework over `wgpu`. None allow researchers to remain inside standard Python PyTorch, use PyTorch autograd and optimizers, and compile arbitrary FX graphs to WGSL through `torch.compile`.

We weighed extending an existing WebGPU runtime or contributing directly to PyTorch core. Export-based engines such as ONNX Runtime Web and MLC-LLM assume static compiled graphs rather than PyTorch's dynamic dispatcher and autograd engine, so adding native eager training and TorchInductor lowering would duplicate much of PyTorch's runtime. Conversely, upstreaming directly into PyTorch core is premature before a backend achieves broad operator coverage, cross-platform CI stability, and predictable performance. Building `torch-webgpu` as an out-of-tree `PrivateUse1` package follows PyTorch's recommended path for maturing a backend independently while leaving upstream integration open.

# Software design

`torch-webgpu` pairs a C++ runtime and eager kernel library with a Python device module and TorchInductor WGSL backend (\autoref{fig:architecture}). We chose Google Dawn [@dawn2024] over Rust's `wgpu-native` because Dawn links directly into PyTorch's C++ extension ABI without an extra FFI layer, exposes asynchronous pipeline compilation via Tint, and covers Vulkan, Metal, D3D12, and OpenGL ES. Several design choices follow directly from constraints in the WebGPU specification and GPU shader compilers.

![System architecture of `torch-webgpu`. The C++ `PrivateUse1` eager dispatcher and Python TorchInductor WGSL compiler share a thread-safe runtime core over Google Dawn across Vulkan, Metal, D3D12, and OpenGL ES.\label{fig:architecture}](paper/fig_architecture.pdf){ width=100% }

## Memory, command batching, and buffer bindings

WebGPU buffers do not expose raw device pointers, yet PyTorch storages, views, `from_blob`, and DLPack expect integer addresses. To bridge this safely without dereferencing device memory, `torch-webgpu` assigns each `wgpu::Buffer` a unique, never-reused virtual address range in a registry, resolving any interior pointer back to its buffer and byte offset. Freed buffers return to a size-bucketed caching pool without synchronization fences because WebGPU queues execute commands in submission order. On allocation failure, the allocator flushes cached buffers, retries, and raises `torch.OutOfMemoryError` while keeping the device usable.

Submitting one command buffer per operator quickly bottlenecks on host and driver overhead. A thread-safe `Stream` instead batches up to 128 dispatches into a single compute pass, packing uniforms into a per-batch arena uploaded before submission. Every 16 dispatches, the stream checks whether prior work has finished and submits early if the GPU is idle to reduce single-step latency.

WebGPU also forbids binding the same buffer twice when either use is writable, and caps individual storage bindings at `maxStorageBufferBindingSize` (as low as 128 MiB on spec-minimum adapters). Before launch, `BindingSet` merges aliased tensors onto one binding and binds only the accessed byte window, allowing tensors larger than the binding cap to run transparently whenever each kernel's window fits. Kernels report out-of-bounds indices and invalid sampling parameters via a device-side atomic error flag checked at sync points, while `torch.webgpu.profiler` uses WebGPU timestamp queries to record per-dispatch GPU time.

## Eager WGSL kernels and operator coverage

Rather than maintaining separate shader templates per dtype, `torch-webgpu` binds tensor buffers as 32-bit unsigned integer arrays (or atomic arrays for sub-word writes) and emits load/store helpers for 8-, 16-, 32-, and 64-bit layouts. Half-precision tensors (`float16`, `bfloat16`) compute in `float32`, `int64` is emulated exactly with 32-bit word pairs, and `complex64` runs natively. This trades some peak native-`f16` bandwidth for portability across adapters lacking `shader-f16` and a single codegen path. Because GPU compilers apply fast-math to shaders, kernels preserve PyTorch NaN and infinity behavior by passing special constants through uniforms and shielding sensitive divisions from constant folding.

Specialized kernels cover tiled GEMM, vectorized decode GEMVs, split-K convolutions, register-tiled flash and split-key decode attention, whole-sequence RNNs, FFTs, linear algebra factorizations, sparse formats (COO, CSR, CSC, BSR, BSC), quantization-aware training, and fused optimizers. Unsupported ops and `float64`/`complex128` compute (absent in WebGPU hardware) fall back to the CPU with a one-time warning or raise in strict mode. On PyTorch 2.15, `torch-webgpu` registers native WebGPU kernels for 550 of 686 CPU-dispatched ATen operators (80.2%; \autoref{fig:evaluation}a); most remaining entries are CPU-specific quantized, MKL-DNN, nested-tensor, or `.out` variants.

![Quantitative evaluation of `torch-webgpu` (reproducible via `paper/generate_figures.py --measure-all`). (a) Native `PrivateUse1` kernel coverage on PyTorch 2.15 (550/686 = 80.2%; 7 QAT fake-quantize ops sit in Neural net & QAT). (b) GPU dispatches per layer in `bfloat16` static-cache decoding with zero CPU fallbacks, comparing eager execution, `TORCH_WEBGPU_NO_LINEAR_FUSION=1` (Inductor WGSL without GEMV FX passes), and full `torch.compile`.\label{fig:evaluation}](paper/fig_evaluation.pdf){ width=100% }

## TorchInductor WGSL compiler

For `torch.compile`, `torch-webgpu` registers a WGSL scheduling and wrapper backend with TorchInductor. Pointwise chains, reductions, normalizations, and Philox random sampling fuse into single WGSL shaders. Unused math helpers are stripped before Dawn compiles pipelines asynchronously on worker threads, and binding variants specialize automatically when inputs alias. During lowering, nodes that would exceed the storage-buffer limit materialize their largest inputs early, while small independent kernels fuse horizontally.

Three post-grad FX passes target transformer decode dispatch overhead: stripping key/value copies before grouped-query attention, merging linear projections sharing an activation into one multi-weight GEMV, and folding RMSNorm (with residual add) and SwiGLU into the following GEMV. Across five cached Hugging Face models [@wolf2020transformers] in `bfloat16` static-cache decoding with zero CPU fallbacks, `torch.compile` lowers GPU dispatches per layer by 1.4× to 6.0× (\autoref{fig:evaluation}b). Modern GQA/RMSNorm/SwiGLU models like SmolLM2-135M benefit from all three passes (48.9 to 8.2 dispatches per layer; 1,468 to 246 per step), whereas OPT-125M sees a smaller 1.4× reduction because Hugging Face's OPT implementation triggers a TorchDynamo graph break on `position_ids` and lacks GQA and SwiGLU.

## Scope, testing, and portability

By design, `torch-webgpu` exposes a single in-order WebGPU device (no multi-GPU `torch.distributed`), requires `spawn` rather than `fork` in subprocesses after device initialization, and agrees with PyTorch CPU to `float32` precision rather than bit-for-bit due to GPU denormal flushing and reduction order. Correctness is verified differentially against PyTorch CPU across all 703 OpInfo entries (eager forward, input gradients, and `torch.compile`), a seeded compiler fuzzer, edge-case suites, and 34 C++ unit test suites. Portability checks run under WebGPU's minimum spec limits, and GitHub Actions CI tests PyTorch 2.15 and 2.16 on Vulkan (lavapipe) and OpenGL ES compatibility mode (llvmpipe).

# Research impact statement

`torch-webgpu` has served as the experimental platform for three research studies on portable GPU computing. First, it enabled an empirical characterization of WebGPU dispatch overhead in LLM inference across four GPU vendors, three native backends, and three browsers [@maczan2026webgpu]. Second, controlled fusion experiments built on `torch-webgpu` showed that dispatch count, rather than individual kernel arithmetic quality, dominates single-stream WebGPU decoding latency; this work was presented at the COLM 2026 MOSS and Efficient Reasoning workshops [@maczan2026dispatch]. Third, an earlier inference-focused version of the backend supported a study on distributing PyTorch inference across heterogeneous edge devices presented at DAI '26 in Hong Kong and slated for ACM proceedings [@maczan2026dai]; the present paper documents the substantially expanded, standalone software architecture spanning eager training, 550 native ATen kernels, and the TorchInductor WGSL compiler.

Beyond these studies, `torch-webgpu` is distributed on PyPI with prebuilt wheels and integrates with `transformers`, `accelerate`, `peft`, `diffusers`, `timm`, `torchvision`, `torchmetrics`, and PyTorch Lightning. Automated differential checks verify token-exact greedy generation against CPU across 15 causal language model families and matching outputs across hundreds of Hugging Face model classes.

# AI usage disclosure

The author wrote the initial runtime, compiler prototype, and core architecture manually beginning in October 2025. Starting in January 2026, generative AI coding assistants (Anthropic Claude models) were used to help implement additional operator kernels, WGSL shaders, optimization passes, documentation, and unit tests. An AI assistant (Google Gemini) also assisted with drafting and editing this manuscript and writing the figure scripts. All architectural choices, benchmark measurements, differential checks against PyTorch CPU, and final review of the software and manuscript were carried out by the author.

# Acknowledgements

The author thanks the PyTorch maintainers for documentation on `PrivateUse1` backends and TorchInductor, the W3C GPU for the Web Working Group and Google Dawn contributors for WebGPU and WGSL, Elie Michel for *Learn WebGPU* [@michel2024], and the Huawei Ascend PyTorch team [@ascend2024] for an open `PrivateUse1` reference implementation.

# References
