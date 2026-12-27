#!/usr/bin/env python3
"""Generate publication-ready PDF figures for the torch-webgpu JOSS paper.

Outputs:
  paper/fig_architecture.pdf  -- System architecture and compilation/execution paths
  paper/fig_evaluation.pdf    -- Native ATen op coverage & torch.compile dispatch reduction

Usage:
  # Regenerate PDFs from recorded deterministic measurements (no GPU/HF models needed):
  uv run --no-project --with matplotlib --with numpy python paper/generate_figures.py

  # Re-measure ATen op coverage live from the installed torch_webgpu (and save JSON):
  python paper/generate_figures.py --measure-ops --save-metrics paper/metrics.json

  # Re-measure both ATen coverage and decode dispatches across the five HF models:
  HF_HUB_OFFLINE=1 python paper/generate_figures.py --measure-all --save-metrics paper/metrics.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Deterministic measurement helpers (reproducible on any installed torch_webgpu)
# ---------------------------------------------------------------------------
def categorize_aten_op(name: str) -> str:
    """Assign each CPU-dispatched ATen op in native_functions.yaml to one category."""
    base = name.split(".")[0]
    if "fake_quantize" in base:
        return "Neural net & QAT"
    if any(
        k in base
        for k in (
            "mkldnn", "quantize", "dequantize", "_quant", "int4pack", "int8pack",
            "_nested", "jagged", "_test_", "_foobar", "assert_async", "dep_token",
            "from_file", "for_cpu",
        )
    ):
        return "CPU-only / quant / nested"
    if any(
        k in base
        for k in (
            "sparse", "sspaddmm", "spdiags", "_coalesce", "crow_indices",
            "col_indices", "ccol_indices", "row_indices", "to_sparse",
        )
    ):
        return "Sparse tensors"
    if any(
        k in base
        for k in (
            "linalg", "cholesky", "lu_", "_lu_", "geqrf", "ormqr", "triangular",
            "svd", "eigh", "eig", "mm", "bmm", "addmm", "addmv", "addr", "dot",
            "vdot", "mv", "matmul", "baddbmm", "ger", "orgqr", "inverse", "solve",
            "det", "slogdet", "qr", "pinv", "lstsq",
        )
    ):
        return "GEMM & linalg"
    if any(
        k in base
        for k in (
            "conv", "pool", "batch_norm", "layer_norm", "group_norm", "instance_norm",
            "rms_norm", "softmax", "log_softmax", "nll_loss", "cross_entropy",
            "binary_cross_entropy", "mse_loss", "l1_loss", "smooth_l1", "huber",
            "kl_div", "ctc", "margin_loss", "upsample", "grid_sampler", "col2im",
            "im2col", "embedding", "pad", "scaled_dot_product", "rnn", "lstm",
            "gru", "dropout", "pixel_", "channel_shuffle", "elu", "gelu", "silu",
            "relu", "glu", "mish", "hardshrink", "softshrink", "hardswish",
            "hardsigmoid", "hardtanh", "leaky_relu", "prelu", "rrelu", "selu",
            "celu", "softplus", "threshold", "log_sigmoid", "pdist", "cdist",
            "cosine", "triplet", "adaptive_", "fractional_", "max_unpool",
            "reflection_pad", "replication_pad", "bilinear", "slow_conv", "cudnn",
            "miopen", "fused_sdp", "transform_bias_rescale",
        )
    ):
        return "Neural net & QAT"
    if any(k in base for k in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "stft")):
        return "FFT & spectral"
    if any(
        k in base
        for k in (
            "sort", "topk", "kthvalue", "median", "nanmedian", "mode", "unique",
            "searchsorted", "isin", "histc", "histogram", "bincount", "bucketize",
            "index", "gather", "scatter", "take", "put", "nonzero", "masked_",
            "select", "slice", "cat", "stack", "split", "chunk", "flip", "roll",
            "rot90", "narrow", "repeat", "tile", "tril", "triu", "diag", "trace",
            "renorm", "argwhere",
        )
    ):
        return "Indexing & sorting"
    if any(
        k in base
        for k in (
            "sum", "mean", "prod", "var", "std", "norm", "amax", "amin", "max",
            "min", "argmax", "argmin", "all", "any", "cumsum", "cumprod", "cummax",
            "cummin", "logcumsumexp", "logsumexp", "nansum", "nanmean", "quantile",
            "aminmax", "count_nonzero", "dist",
        )
    ):
        return "Reductions & scans"
    if any(
        k in base
        for k in (
            "rand", "normal", "uniform", "bernoulli", "exponential", "geometric",
            "cauchy", "log_normal", "poisson", "gamma", "dirichlet", "multinomial",
            "philox", "binomial",
        )
    ):
        return "Random sampling"
    return "Elementwise & math"


def measure_op_coverage() -> list[tuple[str, int, int]]:
    import torch
    import torchgen
    import yaml
    import torch_webgpu  # noqa: F401 - registers PrivateUse1 kernels

    path = os.path.join(
        os.path.dirname(torchgen.__file__), "packaged/ATen/native/native_functions.yaml"
    )
    with open(path) as f:
        entries = yaml.load(f, Loader=yaml.CSafeLoader)

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for e in entries:
        name = e["func"].split("(")[0]
        dispatch = e.get("dispatch") or {}
        keys = set()
        for k in dispatch:
            keys.update(x.strip() for x in k.split(","))
        if "CPU" not in keys:
            continue
        qual = "aten::" + name.split(".")[0]
        overload = name.split(".")[1] if "." in name else ""
        try:
            has = torch._C._dispatch_has_kernel_for_dispatch_key(
                qual + ("." + overload if overload else ""), "PrivateUse1"
            )
        except RuntimeError:
            has = False
        cat = categorize_aten_op(name)
        counts[cat][0] += int(has)
        counts[cat][1] += 1

    rows = [(k, v[0], v[1]) for k, v in counts.items()]
    rows.sort(key=lambda r: -(r[1] / r[2]))
    return rows


DECODE_MODELS = [
    ("SmolLM2-135M\n(Llama, 30L)", "HuggingFaceTB/SmolLM2-135M", "sdpa"),
    ("Pythia-160M\n(GPT-NeoX, 12L)", "EleutherAI/pythia-160m-deduped", "sdpa"),
    ("GPT-2\n(124M, 12L)", "openai-community/gpt2", "sdpa"),
    ("GPT-Neo-125M\n(12L)", "EleutherAI/gpt-neo-125m", "eager"),
    ("OPT-125M\n(12L)", "facebook/opt-125m", "sdpa"),
]


def measure_decode_dispatches() -> list[tuple[str, int, int, int, int]]:
    import torch
    import torch_webgpu
    from transformers import AutoModelForCausalLM, StaticCache

    warnings.filterwarnings("ignore")
    rows: list[tuple[str, int, int, int, int]] = []
    for label, model_id, attn_impl in DECODE_MODELS:
        gc.collect()
        torch.webgpu.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn_impl
        ).eval().to("webgpu")
        layers = getattr(
            model.config,
            "num_hidden_layers",
            getattr(model.config, "n_layer", getattr(model.config, "num_layers", 0)),
        )

        def run_mode(compile_it: bool, no_linear: str) -> int:
            torch._dynamo.reset()
            os.environ["TORCH_WEBGPU_NO_LINEAR_FUSION"] = no_linear
            cache = StaticCache(config=model.config, max_cache_len=64)
            prompt = torch.randint(0, 1000, (1, 16), device="webgpu")
            with torch.no_grad():
                model(prompt, past_key_values=cache, cache_position=torch.arange(16, device="webgpu"))
            torch.webgpu.synchronize()

            fn = torch.compile(model.forward) if compile_it else model.forward
            tok = torch.randint(0, 1000, (1, 1), device="webgpu")
            with torch.no_grad():
                for pos in (16, 17):
                    fn(tok, past_key_values=cache, cache_position=torch.tensor([pos], device="webgpu"))
            torch.webgpu.synchronize()

            fb0 = set(torch_webgpu._C._fallback_ops())
            d0 = torch_webgpu._C._runtime_stats()["dispatches"]
            with torch.no_grad():
                for pos in range(18, 26):
                    fn(tok, past_key_values=cache, cache_position=torch.tensor([pos], device="webgpu"))
            torch.webgpu.synchronize()
            d1 = torch_webgpu._C._runtime_stats()["dispatches"]
            fallbacks = sorted(set(torch_webgpu._C._fallback_ops()) - fb0)
            assert not fallbacks, f"Unexpected CPU fallbacks for {model_id}: {fallbacks}"
            del cache
            torch._dynamo.reset()
            gc.collect()
            torch.webgpu.empty_cache()
            return int(round((d1 - d0) / 8))

        eager = run_mode(False, "0")
        no_gemv_fx = run_mode(True, "1")
        full = run_mode(True, "0")
        rows.append((label, layers, eager, no_gemv_fx, full))
        del model
        gc.collect()
        torch.webgpu.empty_cache()

    return rows


# ---------------------------------------------------------------------------
# Recorded deterministic snapshot (PyTorch 2.15, verified with --measure-all)
# ---------------------------------------------------------------------------
OP_COVERAGE_ROWS = [
    ("FFT & spectral", 6, 6),
    ("Elementwise & math", 186, 191),
    ("Reductions & scans", 49, 54),
    ("Indexing & sorting", 69, 79),
    ("Neural net & QAT", 156, 203),
    ("GEMM & linalg", 63, 86),
    ("Random sampling", 15, 21),
    ("Sparse tensors", 6, 9),
    ("CPU-only / quant / nested", 0, 37),
]

DECODE_DISPATCH_ROWS = [
    # (label, layers, eager_total, no_gemv_fx_total, full_total)
    ("SmolLM2-135M\n(Llama, 30L)", 30, 1468, 426, 246),
    ("Pythia-160M\n(GPT-NeoX, 12L)", 12, 381, 117, 117),
    ("GPT-2\n(124M, 12L)", 12, 314, 124, 124),
    ("GPT-Neo-125M\n(12L)", 12, 389, 207, 171),
    ("OPT-125M\n(12L)", 12, 271, 222, 198),
]


# ---------------------------------------------------------------------------
# Figure 1: Architecture diagram (pure inch-space rounded Material cards)
# ---------------------------------------------------------------------------
def build_architecture_figure(out_path: Path, op_have: int, op_total: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from style import PALETTE, apply_google_paper_style, draw_rounded_box_in

    apply_google_paper_style()
    W, H = 6.30, 4.18
    fig = plt.figure(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor(PALETTE["white"])

    def ftext(x, y, s, *, size=7.5, color=PALETTE["ink"], weight="regular",
              family="sans-serif", ha="center", va="center", zorder=6, linespacing=1.22):
        fig.text(
            x / W,
            y / H,
            s,
            fontsize=size,
            color=color,
            fontweight=weight,
            fontfamily=family,
            ha=ha,
            va=va,
            zorder=zorder,
            linespacing=linespacing,
        )

    def farrow(x0, y0, x1, y1, color=PALETTE["charcoal"], lw=1.25, style="-|>"):
        arr = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=style,
            mutation_scale=8.5,
            linewidth=lw,
            color=color,
            capstyle="round",
            joinstyle="round",
            transform=fig.dpi_scale_trans,
            zorder=5,
        )
        fig.patches.append(arr)

    def pill_chip(x, y, w, h, title, body, fill, alpha=1.0, edge="none", edge_lw=0.0):
        draw_rounded_box_in(fig, x, y, w, h, facecolor=fill, alpha=alpha,
                            edgecolor=edge, lw=edge_lw, radius_pt=5.5, zorder=2)
        ftext(x + 0.09, y + h - 0.115, title, size=7.2, weight="medium", ha="left", va="center")
        ftext(x + 0.09, y + 0.165, body, size=6.25, color=PALETTE["charcoal"],
              family="monospace", ha="left", va="center", linespacing=1.25)

    pad_x = 0.08
    full_w = W - 2 * pad_x

    # 1. Top layer: PyTorch User Code & Ecosystem
    y_top, h_top = 3.60, 0.50
    draw_rounded_box_in(fig, pad_x, y_top, full_w, h_top, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    draw_rounded_box_in(fig, pad_x + 0.09, y_top + 0.12, 1.42, 0.26,
                        facecolor=PALETTE["blue"], alpha=0.20, radius_pt=5.5, zorder=2)
    ftext(pad_x + 0.80, y_top + 0.25, "PyTorch User Code", size=7.6, weight="medium")
    ftext(pad_x + 1.63, y_top + 0.33,
          'device="webgpu"  ·  torch.webgpu  ·  torch.accelerator  ·  torch.compile()',
          size=6.35, family="monospace", color=PALETTE["ink"], ha="left")
    ftext(pad_x + 1.63, y_top + 0.155,
          "Drop-in support for transformers, accelerate, PEFT, diffusers, timm, torchvision, and Lightning",
          size=6.7, color=PALETTE["axis"], ha="left")

    # 2. Middle split: Left = Eager PrivateUse1, Right = Compiled TorchInductor WGSL
    y_mid, h_mid = 1.84, 1.50
    gutter = 0.16
    col_w = (full_w - gutter) / 2.0
    x_left = pad_x
    x_right = pad_x + col_w + gutter

    draw_rounded_box_in(fig, x_left, y_mid, col_w, h_mid, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    draw_rounded_box_in(fig, x_left + 0.08, y_mid + h_mid - 0.29, col_w - 0.16, 0.21,
                        facecolor=PALETTE["orange"], alpha=0.22, radius_pt=5.5, zorder=2)
    ftext(x_left + col_w / 2, y_mid + h_mid - 0.185,
          "Eager Path: PrivateUse1 Dispatcher (C++)", size=7.5, weight="medium")

    pill_chip(
        x_left + 0.08, y_mid + 0.62, col_w - 0.16, 0.51,
        f"Native ATen Kernels ({op_have} / {op_total} ops)",
        "GEMM/GEMV · Flash & decode SDPA · conv\nRNN · FFT · linalg · sparse · QAT",
        PALETTE["white"], alpha=1.0, edge=PALETTE["border"], edge_lw=0.6,
    )
    pill_chip(
        x_left + 0.08, y_mid + 0.08, col_w - 0.16, 0.47,
        "Dtype-Generic WGSL + Boxed CPU Fallback",
        "u32 storage · f32 opmath · exact i64\ncomplex64 · float64 / gaps → CPU",
        PALETTE["sand_fill"], alpha=0.45, edge=PALETTE["sand_edge"], edge_lw=0.7,
    )

    draw_rounded_box_in(fig, x_right, y_mid, col_w, h_mid, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    draw_rounded_box_in(fig, x_right + 0.08, y_mid + h_mid - 0.29, col_w - 0.16, 0.21,
                        facecolor=PALETTE["orange"], alpha=0.22, radius_pt=5.5, zorder=2)
    ftext(x_right + col_w / 2, y_mid + h_mid - 0.185,
          "Compiled Path: TorchInductor WGSL Backend", size=7.5, weight="medium")

    pill_chip(
        x_right + 0.08, y_mid + 0.62, col_w - 0.16, 0.51,
        "WebGPU Post-Grad FX Passes",
        "strip_repeat_kv · fuse_parallel_linears\nRMSNorm/SwiGLU GEMV prologues · buf cap",
        PALETTE["coral"], alpha=0.22, edge="none",
    )
    pill_chip(
        x_right + 0.08, y_mid + 0.08, col_w - 0.16, 0.47,
        "WGSLScheduling & Runtime Runner",
        "fused pointwise/reduction · Philox RNG\nunused-fn strip · alias variants",
        PALETTE["white"], alpha=1.0, edge=PALETTE["border"], edge_lw=0.6,
    )

    # 3. Shared Runtime Core (csrc/core)
    y_core, h_core = 0.80, 0.80
    draw_rounded_box_in(fig, pad_x, y_core, full_w, h_core, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    ftext(pad_x + 0.10, y_core + h_core - 0.115,
          "Shared WebGPU Runtime Core (csrc/core)", size=7.5, weight="medium", ha="left")
    ftext(W - pad_x - 0.10, y_core + h_core - 0.115,
          "Thread-safe global queue · clean atexit shutdown", size=6.6, color=PALETTE["axis"], ha="right")

    n_sub = 4
    sub_gap = 0.08
    sub_w = (full_w - 0.16 - (n_sub - 1) * sub_gap) / n_sub
    sub_items = [
        ("Batched Stream", "uniform arena\nearly submit\nasync err flag", PALETTE["sage_fill"], 0.85, PALETTE["sage_edge"], 0.7),
        ("BindingSet", "windowed bufs\n(>128 MiB)\nalias merge", PALETTE["white"], 1.0, PALETTE["border"], 0.6),
        ("VA Allocator", "bucketed pool\nOOM recovery\nDLPack ptrs", PALETTE["white"], 1.0, PALETTE["border"], 0.6),
        ("Pipelines & Prof", "async Dawn\ncompile cache\nGPU timestamps", PALETTE["sage_fill"], 0.85, PALETTE["sage_edge"], 0.7),
    ]
    for idx, (stitle, sbody, sfill, salpha, sedge, slw) in enumerate(sub_items):
        sx = pad_x + 0.08 + idx * (sub_w + sub_gap)
        sy = y_core + 0.075
        sh = 0.475
        draw_rounded_box_in(fig, sx, sy, sub_w, sh, facecolor=sfill, alpha=salpha,
                            edgecolor=sedge, lw=slw, radius_pt=5.0, zorder=2)
        ftext(sx + sub_w / 2, sy + sh - 0.095, stitle, size=7.0, weight="medium")
        ftext(sx + sub_w / 2, sy + 0.175, sbody, size=6.1, family="monospace",
              color=PALETTE["charcoal"], linespacing=1.18)

    # 4. Bottom layer: Dawn WebGPU -> Native GPU APIs
    y_bot, h_bot = 0.07, 0.46
    draw_rounded_box_in(fig, pad_x, y_bot, full_w, h_bot, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    draw_rounded_box_in(fig, pad_x + 0.09, y_bot + 0.08, 1.48, 0.30,
                        facecolor=PALETTE["blue"], alpha=0.20, radius_pt=5.5, zorder=2)
    ftext(pad_x + 0.83, y_bot + 0.23, "Google Dawn (WebGPU)", size=7.3, weight="medium")

    backends = [
        ("Vulkan", "Linux / Win"),
        ("Metal", "macOS"),
        ("D3D12", "Windows"),
        ("OpenGL ES", "compat / CI"),
    ]
    bx0 = pad_x + 1.68
    bw = (W - pad_x - 0.09 - bx0 - 3 * 0.08) / 4.0
    for idx, (bname, bplat) in enumerate(backends):
        bx = bx0 + idx * (bw + 0.08)
        draw_rounded_box_in(fig, bx, y_bot + 0.07, bw, 0.32,
                            facecolor=PALETTE["white"], edgecolor=PALETTE["border"], lw=0.6,
                            radius_pt=5.0, zorder=2)
        ftext(bx + bw / 2, y_bot + 0.285, bname, size=7.0, weight="medium", color=PALETTE["ink"])
        ftext(bx + bw / 2, y_bot + 0.16, bplat, size=6.2, color=PALETTE["axis"])

    # Connecting arrows
    farrow(x_left + col_w / 2, y_top, x_left + col_w / 2, y_mid + h_mid + 0.015, color=PALETTE["blue"])
    farrow(x_right + col_w / 2, y_top, x_right + col_w / 2, y_mid + h_mid + 0.015, color=PALETTE["blue"])
    ftext(x_left + col_w / 2 - 0.08, (y_top + y_mid + h_mid) / 2, "ATen ops", size=6.5,
          color=PALETTE["axis"], ha="right")
    ftext(x_right + col_w / 2 + 0.08, (y_top + y_mid + h_mid) / 2, "FX / Inductor", size=6.5,
          color=PALETTE["axis"], ha="left")

    farrow(x_right, y_mid + 0.88, x_left + col_w, y_mid + 0.88, color=PALETTE["orange"], lw=1.2)

    farrow(x_left + col_w / 2, y_mid, x_left + col_w / 2, y_core + h_core + 0.015, color=PALETTE["orange"])
    farrow(x_right + col_w / 2, y_mid, x_right + col_w / 2, y_core + h_core + 0.015, color=PALETTE["orange"])
    ftext(x_left + col_w / 2 - 0.08, (y_mid + y_core + h_core) / 2, "WGSL launch", size=6.4,
          color=PALETTE["axis"], ha="right")
    ftext(x_right + col_w / 2 + 0.08, (y_mid + y_core + h_core) / 2, "_wgsl_run", size=6.4,
          family="monospace", color=PALETTE["axis"], ha="left")

    farrow(W / 2, y_core, W / 2, y_bot + h_bot + 0.015, color=PALETTE["charcoal"])
    ftext(W / 2 + 0.10, (y_core + y_bot + h_bot) / 2, "WebGPU C++ API (Tint: SPIR-V / MSL / DXIL)",
          size=6.4, color=PALETTE["axis"], ha="left")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor=PALETTE["white"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Two-panel quantitative evaluation (Op coverage + Decode dispatches)
# ---------------------------------------------------------------------------
def build_evaluation_figure(
    out_path: Path,
    op_rows: list[tuple[str, int, int]],
    decode_rows: list[tuple[str, int, int, int, int]],
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from style import PALETTE, add_rounded_cards, apply_google_paper_style, draw_pill_bar

    apply_google_paper_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(6.30, 3.05),
        dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.50},
    )
    fig.subplots_adjust(left=0.22, right=0.97, top=0.81, bottom=0.17)

    # ---------------- Panel (a): ATen operator coverage ----------------
    labels_a = [r[0] for r in op_rows][::-1]
    have_a = [r[1] for r in op_rows][::-1]
    tot_a = [r[2] for r in op_rows][::-1]
    pct_a = [100.0 * h / t for h, t in zip(have_a, tot_a)]
    overall_have = sum(have_a)
    overall_tot = sum(tot_a)
    overall_pct = 100.0 * overall_have / overall_tot
    y_a = np.arange(len(labels_a))

    ax1.set_xlim(0, 136)
    ax1.set_ylim(-0.65, len(labels_a) - 0.35)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=7.3, color=PALETTE["axis"])
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.5)
    ax1.xaxis.grid(True, color=PALETTE["white"], lw=0.9, zorder=0)
    ax1.yaxis.grid(False)
    ax1.set_xlabel("Native WebGPU kernels (%)", fontsize=8.2, labelpad=5)
    ax1.set_title(
        f"(a) ATen op coverage ({overall_have} / {overall_tot} = {overall_pct:.1f}%)",
        fontsize=7.9, fontweight="medium", loc="left", pad=9,
    )
    ax1.axvline(overall_pct, color=PALETTE["ref"], ls="--", lw=0.75, zorder=1)

    # ---------------- Panel (b): Decode dispatches per layer ----------------
    labels_b = [r[0] for r in decode_rows][::-1]
    eager_pl = [r[2] / r[1] for r in decode_rows][::-1]
    no_gemv_pl = [r[3] / r[1] for r in decode_rows][::-1]
    full_pl = [r[4] / r[1] for r in decode_rows][::-1]
    y_b = np.arange(len(labels_b))

    ax2.set_xlim(0, 62)
    ax2.set_ylim(-0.65, len(labels_b) - 0.35)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=7.1, color=PALETTE["axis"])
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.xaxis.grid(True, color=PALETTE["white"], lw=0.9, zorder=0)
    ax2.yaxis.grid(False)
    ax2.set_xlabel("GPU dispatches per layer (lower is better)", fontsize=8.2, labelpad=5)
    ax2.set_title("(b) Decode dispatches (0 CPU fallbacks)", fontsize=7.9,
                  fontweight="medium", loc="left", pad=9)

    add_rounded_cards(fig, [ax1, ax2], pad_pt=3.5, radius_pt=7.0)

    # Panel (a) full-stadium capsule pill bars
    for yi, p, h, t in zip(y_a, pct_a, have_a, tot_a):
        draw_pill_bar(ax1, 0, 100, yi, height_pt=7.0, facecolor=PALETTE["white"],
                      edgecolor=PALETTE["border"], lw=0.5, zorder=2)
        if p > 0:
            draw_pill_bar(ax1, 0, p, yi, height_pt=7.0, facecolor=PALETTE["orange"], zorder=3)
        ax1.text(103.5, yi, f"{h}/{t}", va="center", ha="left",
                 fontsize=7.0, color=PALETTE["ink"], zorder=5)

    ax1.text(overall_pct - 3.7, 0.0, f"overall {overall_pct:.1f}%", fontsize=6.4,
             color=PALETTE["axis"], ha="right", va="center", zorder=4)

    # Panel (b) grouped horizontal stadium pill bars
    bar_h = 5.4
    dy = 0.22
    for yi, e_val, i_val, f_val in zip(y_b, eager_pl, no_gemv_pl, full_pl):
        draw_pill_bar(ax2, 0, e_val, yi + dy, height_pt=bar_h, facecolor=PALETTE["blue"], zorder=3)
        draw_pill_bar(ax2, 0, i_val, yi, height_pt=bar_h, facecolor=PALETTE["coral"], zorder=3)
        draw_pill_bar(ax2, 0, f_val, yi - dy, height_pt=bar_h, facecolor=PALETTE["orange"], zorder=3)

        ax2.text(e_val + 1.1, yi + dy, f"{e_val:.1f}", va="center", ha="left",
                 fontsize=6.9, color=PALETTE["axis"], zorder=5)
        factor = e_val / f_val
        ax2.text(f_val + 1.1, yi - dy, f"{f_val:.1f} ({factor:.1f}×)", va="center", ha="left",
                 fontsize=6.9, fontweight="medium", color=PALETTE["ink"], zorder=5)

    legend_handles = [
        Line2D([0], [0], color=PALETTE["blue"], lw=5.0, solid_capstyle="round", label="Eager WebGPU (b)"),
        Line2D([0], [0], color=PALETTE["coral"], lw=5.0, solid_capstyle="round", label="Inductor WGSL, no GEMV FX (b)"),
        Line2D([0], [0], color=PALETTE["orange"], lw=5.0, solid_capstyle="round", label="Native WebGPU (a) / Full torch.compile (b)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.35,
        columnspacing=0.95,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor=PALETTE["white"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate JOSS paper figures for torch-webgpu.")
    ap.add_argument("--measure-ops", action="store_true",
                    help="Re-measure ATen op coverage from the installed torch_webgpu.")
    ap.add_argument("--measure-all", action="store_true",
                    help="Re-measure both ATen op coverage and HF decode dispatches live.")
    ap.add_argument("--from-metrics", type=Path, default=None,
                    help="Load previously saved metrics JSON instead of built-in snapshot.")
    ap.add_argument("--save-metrics", type=Path, default=None,
                    help="Save measured metrics to JSON.")
    ap.add_argument("--no-plot", action="store_true",
                    help="Only collect/save metrics without invoking Matplotlib.")
    args = ap.parse_args()

    op_rows = OP_COVERAGE_ROWS
    decode_rows = DECODE_DISPATCH_ROWS

    if args.from_metrics:
        data = json.loads(args.from_metrics.read_text())
        op_rows = [tuple(r) for r in data["op_coverage"]]
        decode_rows = [tuple(r) for r in data["decode_dispatches"]]
    if args.measure_ops or args.measure_all:
        op_rows = measure_op_coverage()
    if args.measure_all:
        decode_rows = measure_decode_dispatches()

    if args.save_metrics:
        args.save_metrics.write_text(
            json.dumps({"op_coverage": op_rows, "decode_dispatches": decode_rows}, indent=2) + "\n"
        )
        print("Saved metrics:", args.save_metrics)

    if not args.no_plot:
        op_have = sum(r[1] for r in op_rows)
        op_total = sum(r[2] for r in op_rows)
        build_architecture_figure(OUT_DIR / "fig_architecture.pdf", op_have, op_total)
        build_evaluation_figure(OUT_DIR / "fig_evaluation.pdf", op_rows, decode_rows)
        print("Generated:", OUT_DIR / "fig_architecture.pdf", OUT_DIR / "fig_evaluation.pdf")


if __name__ == "__main__":
    main()
