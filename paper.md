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
date: 26 December 2026
bibliography: paper.bib
---

# Summary

`torch-webgpu` is an open-source backend and compiler that lets PyTorch run on any graphics hardware supporting WebGPU. Once imported, the package adds `"webgpu"` as a standard PyTorch device alongside CPU and CUDA, exposes familiar device-management utilities under `torch.webgpu`, and connects `torch.compile` to a WebGPU Shading Language (WGSL) code generator built on TorchInductor. Behind this single Python interface, tensor operations compile to WGSL compute shaders and run through Google Dawn across Vulkan, Metal, Direct3D 12, and OpenGL ES. As a result, researchers can take existing PyTorch inference and training scripts, including models from libraries such as Hugging Face `transformers`, `diffusers`, `timm`, `accelerate`, and PyTorch Lightning, and run them on heterogeneous desktops, laptops, and edge GPUs without rewriting model code or exporting to an external format.

# Statement of need

PyTorch [@paszke2019pytorch; @ansel2024pytorch2] is the default environment for much of modern machine learning research, yet its GPU support remains tightly tied to specific hardware vendors and operating systems. Full-featured GPU execution is largely limited to NVIDIA CUDA and Apple Metal. Researchers working on mixed Linux and Windows workstations, integrated graphics, AMD or Intel GPUs without specialized software stacks, or heterogeneous edge hardware often face an awkward choice: fall back to slow CPU execution, maintain separate vendor toolchains, or leave PyTorch altogether.

WebGPU [@webgpu2024] and its shading language WGSL [@wgsl2026] offer an attractive alternative. WebGPU defines a single, modern compute interface that maps onto Vulkan, Metal, Direct3D 12, and OpenGL ES on desktop and mobile systems, and is supported across major web browsers. Until now, however, using WebGPU for machine learning usually meant exporting a trained model to a separate inference engine. That export step gets in the way of everyday research: it breaks eager debugging, custom Python modules, automatic differentiation, optimizers, and mixed-precision training loops, and it makes apples-to-apples performance studies harder to interpret.

`torch-webgpu` closes this gap by bringing WebGPU directly inside PyTorch. Researchers can train, fine-tune, profile, and compile unmodified PyTorch models on `device="webgpu"`, while relying on GPU timestamp queries and differential checks against PyTorch's CPU implementation to verify both speed and numerical accuracy.

# State of the field

Existing frameworks generally cover either PyTorch extensibility or WebGPU execution. Within PyTorch, first-party GPU backends target vendor stacks such as CUDA, ROCm, MPS, and XPU. Out-of-tree `PrivateUse1` extensions like Huawei Ascend's `torch_npu` [@ascend2024] similarly target proprietary accelerators rather than a portable graphics API, while PyTorch's built-in Vulkan backend is scoped to mobile inference rather than general eager training and TorchInductor compilation.

On the WebGPU side, several tools execute neural networks on WGSL shaders with different workflows. TensorFlow.js [@smilkov2019tensorflowjs] targets browser JavaScript, ONNX Runtime Web [@onnxruntime] runs exported ONNX graphs, and MLC-LLM [@mlcllm] compiles selected language models via Apache TVM [@chen2018tvm]. Outside Python, Burn [@burn] offers a Rust deep learning framework over `wgpu`. None of these allow researchers to stay inside standard PyTorch, use PyTorch's autograd engine and optimizers, and compile arbitrary FX graphs to WGSL through `torch.compile`.

We considered extending an existing WebGPU runtime or contributing directly to PyTorch core. Export-based engines such as ONNX Runtime Web and MLC-LLM assume static compiled graphs rather than PyTorch's dynamic dispatcher and autograd engine, so adding native eager training and TorchInductor lowering would duplicate much of PyTorch's runtime. Upstreaming directly into PyTorch core, on the other hand, requires mature operator coverage, cross-platform CI stability, and predictable performance first. Building `torch-webgpu` as an out-of-tree `PrivateUse1` package follows PyTorch's recommended path for maturing a backend independently while keeping upstream integration open.

# Software design

`torch-webgpu` combines a C++ runtime and eager kernel library with a Python device module and TorchInductor WGSL backend, linked against Google Dawn [@dawn2024] (\autoref{fig:architecture}). Several of its core design decisions are shaped directly by rules in the WebGPU specification and by how native GPU drivers compile shaders.

![System architecture of `torch-webgpu`. Both the C++ `PrivateUse1` eager dispatcher and the Python TorchInductor WGSL compiler share a thread-safe WebGPU runtime core targeting Google Dawn across Vulkan, Metal, D3D12, and OpenGL ES.\label{fig:architecture}](paper/fig_architecture.pdf){ width=100% }

## Memory, command batching, and buffer bindings

WebGPU buffers do not expose raw device pointers, yet PyTorch storages, views, `from_blob`, and DLPack expect integer addresses. To bridge this gap safely, `torch-webgpu` assigns each `wgpu::Buffer` a unique, never-reused virtual address range in a registry, resolving any interior pointer back to its buffer and byte offset without dereferencing it. Freed buffers return to a size-bucketed caching pool without explicit fences, since WebGPU queues execute commands in submission order. On allocation failure, the allocator flushes cached buffers, retries, and raises `torch.OutOfMemoryError` while keeping the device usable.

Submitting one command buffer per operator would bottleneck on host and driver overhead. A thread-safe `Stream` instead batches up to 128 dispatches into a single compute pass, packing uniforms into a per-batch arena uploaded before submission. Every 16 dispatches, the stream also checks whether prior work has finished and submits early if the GPU is idle, reducing single-step latency.

WebGPU further forbids binding the same buffer twice when either use is writable, and caps individual storage bindings at `maxStorageBufferBindingSize` (as low as 128 MiB on spec-minimum adapters). Before launch, `BindingSet` merges aliased tensors onto one binding and binds only the accessed byte window, so tensors larger than the binding cap run transparently whenever each kernel's window fits. Kernels report out-of-bounds indices and invalid sampling parameters via a device-side atomic error flag checked at sync points, while `torch.webgpu.profiler` uses WebGPU timestamp queries to report per-dispatch GPU time.

## Eager WGSL kernels and operator coverage

Rather than writing separate shader templates per storage format, `torch-webgpu` binds tensor buffers as 32-bit unsigned integer arrays (or atomic arrays for sub-word writes) and emits load/store helpers for 8-, 16-, 32-, and 64-bit types. Half-precision tensors (`float16`, `bfloat16`) compute in `float32`, `int64` is emulated exactly with 32-bit word pairs, and `complex64` runs natively. Because GPU compilers apply fast-math to compute shaders, kernels preserve PyTorch NaN and infinity behavior by passing special constants through uniforms and shielding sensitive divisions from constant folding.

Alongside this generic elementwise and reduction engine, specialized kernels cover tiled GEMM, vectorized decode GEMVs, split-K convolutions, register-tiled flash and split-key decode attention, whole-sequence RNNs, FFTs, linear algebra factorizations, sparse layouts (COO, CSR, CSC, BSR, and BSC), quantization-aware training, and fused optimizers. Unsupported operations, along with `float64` and `complex128` compute (which WebGPU hardware lacks), fall back to the CPU with a one-time warning or raise an error in strict mode. On PyTorch 2.15, `torch-webgpu` provides native WebGPU kernels for 550 of 686 CPU-dispatched ATen operators (80.2%; \autoref{fig:evaluation}a); most remaining entries are CPU-specific quantized, MKL-DNN, nested-tensor, or `.out` variants.

![Quantitative evaluation of `torch-webgpu`. (a) Native `PrivateUse1` WebGPU kernel coverage across PyTorch 2.15 CPU-dispatched ATen operators (550/686 = 80.2%; 7 QAT fake-quantize ops are included in Neural net & QAT). (b) GPU dispatches per transformer layer during `bfloat16` static-cache decoding across five Hugging Face models with zero CPU fallbacks.\label{fig:evaluation}](paper/fig_evaluation.pdf){ width=100% }

## TorchInductor WGSL compiler

For `torch.compile`, `torch-webgpu` registers a WGSL scheduling and wrapper code generator with TorchInductor. Pointwise chains, reductions, normalizations, and Philox random sampling fuse into single WGSL shaders. Unused math-library helpers are stripped before Dawn compiles pipelines asynchronously on worker threads, and binding variants specialize automatically when inputs alias. During lowering, nodes that would exceed the adapter's storage-buffer limit materialize their largest inputs early, while small independent kernels fuse horizontally.

Three post-grad FX passes specifically reduce decode-time dispatch overhead in transformers. One removes key and value copies before grouped-query attention so the kernel reads shared heads directly. A second merges projections sharing an activation into a single multi-weight GEMV dispatch. A third folds RMSNorm (with residual addition) and SwiGLU into the following GEMV. Across five cached Hugging Face causal language models [@wolf2020transformers] in `bfloat16` with static KV caches and zero CPU fallbacks, `torch.compile` lowers GPU dispatches per layer by 1.4× to 6.0×, cutting SmolLM2-135M from 48.9 to 8.2 dispatches per layer (1,468 to 246 per step; \autoref{fig:evaluation}b).

## Testing and portability

Operators and compiler passes are tested differentially against PyTorch CPU across all 703 PyTorch OpInfo entries (eager forward, input gradients, and `torch.compile`), a seeded compiler fuzzer, numerical edge-case suites, and 34 C++ unit test suites. Portability checks run under WebGPU's minimum spec limits, and GitHub Actions CI tests PyTorch 2.15 and 2.16 on Vulkan (Mesa lavapipe) and OpenGL ES compatibility mode (llvmpipe).

# Research impact statement

`torch-webgpu` has already served as the experimental platform for three studies on portable GPU machine learning. First, it enabled an empirical study of WebGPU dispatch overhead in large language model inference across four GPU vendors, three native graphics backends, and three browsers [@maczan2026webgpu]. Second, controlled kernel-fusion experiments built on `torch-webgpu` showed that dispatch count, rather than individual kernel arithmetic efficiency, is the dominant bottleneck in single-stream WebGPU decoding; this work was presented at the COLM 2026 MOSS and Efficient Reasoning workshops [@maczan2026dispatch]. Third, the backend supported a study on distributing PyTorch inference across heterogeneous edge devices presented at DAI '26 in Hong Kong and slated for ACM proceedings [@maczan2026dai].

Beyond these papers, `torch-webgpu` is distributed on PyPI with prebuilt wheels and works with widely used PyTorch libraries including `transformers`, `accelerate`, `peft`, `diffusers`, `timm`, `torchvision`, `torchmetrics`, and PyTorch Lightning. Automated differential checks confirm token-exact greedy generation against the CPU across 15 causal language model families and matching forward and backward outputs across hundreds of Hugging Face model classes, offering an open testbed for ongoing WebGPU compiler and runtime research.

# AI usage disclosure

The author wrote the initial runtime, compiler prototype, and core architecture manually beginning in October 2025. Starting in January 2026, generative AI coding assistants (Anthropic Claude models) were used to help implement additional operator kernels, WGSL shaders, optimization passes, documentation, and unit tests. An AI assistant (Google Gemini) also assisted with drafting and editing this manuscript and writing the figure generation scripts. All architectural choices, benchmark measurements, differential verification against PyTorch CPU, and final review of the software and paper were carried out by the author.

# Acknowledgements

The author thanks the PyTorch maintainers for documentation on `PrivateUse1` backends and TorchInductor, the W3C GPU for the Web Working Group and the Google Dawn contributors for WebGPU and WGSL, Elie Michel for the *Learn WebGPU* C++ guide [@michel2024], and the Huawei Ascend PyTorch team [@ascend2024] for an open reference implementation of an out-of-tree `PrivateUse1` backend.

# References
