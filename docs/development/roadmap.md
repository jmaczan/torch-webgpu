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
- CI (`.github/workflows/tests.yml`): Dawn builds and caches; the last
  failures (conv2d float16 reference on the runner's CPU, OpenGL ES
  compatibility-mode workgroup limits under `TORCH_WEBGPU_LIMITS=default`)
  are fixed in Dec 2026; confirm green. Wheels: Linux Dawn now builds like
  the tests job; auditwheel repair (Linux) still failed once, its output is
  now annotated.
- Sampling: vocabulary-size softmax, cumsum and top-k no longer run as one
  workgroup per row (softmax 265 -> 40 us, cumsum 345 -> 22 us, top-50
  268 -> 144 us over 152k); sampled generate is now bound by Hugging Face's
  eager logits processors (host time), the top-p full sort (~270 us,
  bitonic) is the largest GPU item left there.

## Next steps

1. **CI green** on both matrix entries; then add macOS (Metal) and Windows
   (D3D12) jobs, and the nightly slow tier.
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
5. **Eager completeness gaps** (currently CPU fallback): linalg
   decompositions, FFT (stft for audio models), complex dtypes, special
   functions pass 2 (Bessel, orthogonal polynomials, igamma), ctc_loss,
   segment_reduce, sparse.
6. **Robustness**: a rare segfault at process exit (mitigated by draining the
   queue at exit; seen again in Dec 2026 during back-to-back model runs, not
   reproducible on rerun) and a one-off hang seen once in the compiler tests;
   recheck the Dawn lazy-clear race workaround when upgrading Dawn.
7. **bf16 compiled exactness**: compiled bf16 generation can differ from
   eager at near-tied logits (Qwen3-0.6B first token: top-2 gap of one bf16
   ulp; GPT-2 after 28 tokens), since Inductor computes fused intermediates
   in f32. Expected, but a tie-aware comparison in the tests would help.
