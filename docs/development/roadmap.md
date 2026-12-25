# Roadmap

## Goal

Make WebGPU a first-class PyTorch backend for portable AI/ML: complete and
correct like CUDA / MPS, as fast as the hardware allows, running anywhere
Dawn does (Vulkan, Metal, D3D12, OpenGL ES; spec-minimum limits), and
developed fearlessly behind extensive differential tests (everything is
checked against PyTorch's CPU results).

Phases: (1) completeness and correctness, (2) per-op performance,
(3) compiler (torch.compile / Inductor) for whole-model performance.

## Where things stand (Dec 2026)

- Eager: every OpInfo op passes forward and backward (float32; subset of
  other dtypes); CPU fallback only for the gaps below. HF LLMs generate
  token-exact vs CPU across ~15 families; ResNet / ViT / ConvNeXt match.
- Compiler: Inductor backend generating fused WGSL (`python/torch_webgpu/_inductor`).
  All OpInfo ops pass compiled, all dtypes. FX passes merge parallel linears,
  strip GQA KV repeats and compute RMSNorm (with its residual add) and
  SwiGLU inside the decode GEMVs; small webgpu kernels fuse horizontally
  (e.g. key / value cache writes). Qwen2.5-0.5B static-cache generate on an
  RTX 5090: ~2.4 ms per token bf16, ~3.0 ms f32 (eager ~165 tok/s);
  GPT-2 ~1 ms per step in f32 and bf16.
- Kernels: tiled GEMM (~33 TFLOPS f32), vectorized GEMVs for f32 / f16 /
  bf16 weights in both layouts (1.2-1.7 TB/s),
  implicit-GEMM convolutions with split-K, flash attention, split-key
  decode attention.
- Tests: OpInfo eager / gradients / compiled, compiler fuzzer, targeted op
  suites, runtime, e2e models, C++ gtests; GPU profiler; `benchmarks/suite.py`.
- Models: `scripts/model_survey.py` builds a tiny random version of every
  transformers architecture and compares outputs and gradients with the CPU,
  eager and compiled. All of the ~320 that run on the CPU with a shrunken
  config match (Dec 2026). With `--testers` it uses the tiny configs of
  transformers' own tests instead: of 1563 model classes (501
  architectures) all that can be compared match, eager. Compiled, one class per
  architecture was checked: 472 match, 28 can't be compared, and Funnel
  takes Inductor over 100 s to compile (on the CPU too). Every `torch.nn` module is checked the same way.
- Recurrent cells (LSTM, GRU), CTC loss, gamma / Dirichlet / Poisson
  sampling and matrix_exp are native.
- CI: `tests.yml` runs PyTorch 2.16 (Vulkan, OpenGL ES) and 2.15 (Vulkan) on
  software GPUs; `build-wheels.yml` builds Python 3.11-3.14 wheels for one
  pinned PyTorch version (`TORCH_VERSION` there; a wheel only works with the
  minor version it was built for) and trains a small model with each.
- Fused optimizers and GradScaler; Bessel, Airy, orthogonal polynomial and
  incomplete gamma functions; complex64 math and matrix products; FFTs of
  any length (`csrc/kernels/fft.cpp`); Cholesky, LU, QR, triangular
  solves, solve / inv / det (`csrc/kernels/factor.cpp`, float32).
- Sampling: vocabulary-size softmax, cumsum and top-k no longer run as one
  workgroup per row (softmax 265 -> 40 us, cumsum 345 -> 22 us, top-50
  268 -> 144 us over 152k); sampled generate is now bound by Hugging Face's
  eager logits processors (host time), the top-p full sort (~270 us,
  bitonic) is the largest GPU item left there.

## Next steps

1. **CI**: add macOS (Metal) and Windows (D3D12) jobs, and the nightly slow
   tier.
2. **Prefill attention**: the flash kernel runs at ~6 TFLOPS (d=64, causal
   2048) after K / V register prefetch; time splits about evenly between
   the QK dot products, the PV products and per-tile overhead (row
   statistics scanned by every lane, barriers, tile loads), so a real gain
   needs a rewrite: register-tiled micro-tiles over more query rows,
   cross-lane (subgroup, with a shared-memory fallback) row max / sum, and
   larger key tiles. Attention is ~40% of a 2048-token prefill
   (Qwen2.5-0.5B bf16: 89 ms; GEMMs ~26 TFLOPS without tensor cores).
   A faster sort (more elements per thread, or radix) would also help
   sampling: bigger shared-memory blocks alone did not.
3. **Tensor cores**: Dawn's experimental subgroup-matrix feature for f16 /
   bf16 GEMM and attention (needs `allow_unsafe_apis`; shader-f16 on NVIDIA
   needs the `vulkan_enable_f16_on_nvidia` toggle).
4. **Decode fusion** (done: RMSNorm + residual and SwiGLU prologues, KV
   cache writes; 11 -> 7 dispatches per layer). Left: query RoPE into the
   decode attention kernel (or a WGSL combo kernel for kernels of different
   sizes), Gemma-style `(1 + w)` norms and LayerNorm prologues. Each
   dependent dispatch costs ~3.6 us of GPU time on Vulkan / NVIDIA, so
   dispatch count still dominates decode beyond weight streaming
   (bf16 Qwen2.5-0.5B: ~1.7 ms pipelined per step vs ~0.6 ms to stream the
   weights). Submits go out early when the GPU is idle
   (`TORCH_WEBGPU_MIN_BATCH`), which cut synced-step latency ~10%.
5. **Eager completeness gaps** (currently CPU fallback): eigh, SVD (one-
   sided Jacobi with a dispatch per round was tried: 3-10x slower than via
   the CPU for single matrices), eig, lstsq, LDL; complex linalg, cumsum / cumprod and
   scatter; the Dirichlet / Beta sampling gradient (its formula needs
   float64), learnable and moving-average fake quantization; of the sparse operators,
   softmax, `sum` over CSR dimensions and the gradient of `sum`. `python scripts/op_coverage.py --missing` lists all.
   LU speed: a single 1024 x 1024 LU took ~20 ms against ~5 ms through the
   CPU (Dec 2026, on a GPU shared with another job; re-measure). The panel
   shader is ~2/3 of it: one workgroup, so a wider split needs
   communication-avoiding pivoting.
   Recurrent networks run a layer and direction as one op
   (`csrc/ops/rnn_sequence.cpp`): hidden sizes up to 128 walk all steps in
   one dispatch, larger ones take one dispatch per step, and each weight
   gradient is one product. Training a two-layer LSTM (hidden 128, 64 steps,
   batch 32) went from 39 to 5 ms (23 ms on the CPU; shared GPU). Still on
   the per-step cells: `proj_size`, torch.func transforms and double backward.
   `TORCH_WEBGPU_RNN=composite|steps|matmul` forces a path.
6. **Robustness**: a one-off hang seen once in the compiler tests; recheck
   the Dawn lazy-clear race workaround when upgrading Dawn. (The segfault at
   process exit was the NVIDIA driver's background shader compiler racing
   with exit(); the device is now destroyed first.)
7. **bf16 compiled exactness**: compiled bf16 generation can differ from
   eager at near-tied logits (Qwen3-0.6B first token: top-2 gap of one bf16
   ulp; GPT-2 after 28 tokens), since Inductor computes fused intermediates
   in f32. Expected, but a tie-aware comparison in the tests would help.
