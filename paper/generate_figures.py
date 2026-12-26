#!/usr/bin/env python3
"""Generate publication-ready PDF figures for the torch-webgpu JOSS paper.

Outputs:
  paper/fig_architecture.pdf  -- System architecture and compilation/execution paths
  paper/fig_evaluation.pdf    -- Native ATen op coverage & torch.compile dispatch reduction

Run with:
  uv run --no-project --with matplotlib --with numpy python paper/generate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from style import (
    PALETTE,
    add_rounded_cards,
    apply_google_paper_style,
    draw_pill_bar,
    draw_rounded_box_in,
)

OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Figure 1: Architecture diagram (pure inch-space rounded Material cards)
# ---------------------------------------------------------------------------
def build_architecture_figure(out_path: Path) -> None:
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

    # Left card: Eager Path (C++ PrivateUse1)
    draw_rounded_box_in(fig, x_left, y_mid, col_w, h_mid, facecolor=PALETTE["card"], radius_pt=7.0, zorder=0)
    draw_rounded_box_in(fig, x_left + 0.08, y_mid + h_mid - 0.29, col_w - 0.16, 0.21,
                        facecolor=PALETTE["orange"], alpha=0.22, radius_pt=5.5, zorder=2)
    ftext(x_left + col_w / 2, y_mid + h_mid - 0.185,
          "Eager Path: PrivateUse1 Dispatcher (C++)", size=7.5, weight="medium")

    pill_chip(
        x_left + 0.08, y_mid + 0.62, col_w - 0.16, 0.51,
        "Native ATen Kernels (550 / 686 ops)",
        "GEMM/GEMV · Flash & decode SDPA · conv\nRNN · FFT · linalg · sparse · QAT",
        PALETTE["white"], alpha=1.0, edge=PALETTE["border"], edge_lw=0.6,
    )
    pill_chip(
        x_left + 0.08, y_mid + 0.08, col_w - 0.16, 0.47,
        "Dtype-Generic WGSL + Boxed CPU Fallback",
        "u32 storage · f32 opmath · exact i64\ncomplex64 · float64 / gaps → CPU",
        PALETTE["sand_fill"], alpha=0.45, edge=PALETTE["sand_edge"], edge_lw=0.7,
    )

    # Right card: Compiled Path (TorchInductor WGSL)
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

    # Compiled path calls native GEMM / SDPA / multi_linear ops
    farrow(x_right, y_mid + 0.88, x_left + col_w, y_mid + 0.88, color=PALETTE["orange"], lw=1.2)

    # Eager & Compiled -> Shared Runtime Core
    farrow(x_left + col_w / 2, y_mid, x_left + col_w / 2, y_core + h_core + 0.015, color=PALETTE["orange"])
    farrow(x_right + col_w / 2, y_mid, x_right + col_w / 2, y_core + h_core + 0.015, color=PALETTE["orange"])
    ftext(x_left + col_w / 2 - 0.08, (y_mid + y_core + h_core) / 2, "WGSL launch", size=6.4,
          color=PALETTE["axis"], ha="right")
    ftext(x_right + col_w / 2 + 0.08, (y_mid + y_core + h_core) / 2, "_wgsl_run", size=6.4,
          family="monospace", color=PALETTE["axis"], ha="left")

    # Shared Runtime Core -> Dawn
    farrow(W / 2, y_core, W / 2, y_bot + h_bot + 0.015, color=PALETTE["charcoal"])
    ftext(W / 2 + 0.10, (y_core + y_bot + h_bot) / 2, "WebGPU C++ API (Tint: SPIR-V / MSL / DXIL)",
          size=6.4, color=PALETTE["axis"], ha="left")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor=PALETTE["white"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Two-panel quantitative evaluation (Op coverage + Decode dispatches)
# ---------------------------------------------------------------------------
# Exact deterministic counts measured against PyTorch 2.15 (scripts/op_coverage.py):
# Total CPU-dispatched ATen entries: 686; native PrivateUse1 kernels: 550 (80.2%).
# The 7 QAT fake_quantize ops are counted in Neural net & QAT; the remaining
# 37 CPU-only / int-quantized / nested entries intentionally run on CPU.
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

# Exact deterministic GPU dispatches per decode step divided by num_hidden_layers
# (static KV cache, bfloat16, 0 CPU fallbacks across all 5 architectures).
# Measured via torch_webgpu._C._runtime_stats()["dispatches"].
DECODE_DISPATCH_ROWS = [
    # (label, layers, eager_total, inductor_only_total, full_total)
    ("SmolLM2-135M\n(Llama, 30L)", 30, 1468, 426, 246),
    ("Pythia-160M\n(GPT-NeoX, 12L)", 12, 381, 117, 117),
    ("GPT-2\n(124M, 12L)", 12, 314, 124, 124),
    ("GPT-Neo-125M\n(12L)", 12, 389, 207, 171),
    ("OPT-125M\n(12L)", 12, 271, 222, 198),
]


def build_evaluation_figure(out_path: Path) -> None:
    apply_google_paper_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(6.30, 3.05),
        dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.50},
    )
    fig.subplots_adjust(left=0.22, right=0.97, top=0.81, bottom=0.17)

    # ---------------- Panel (a): ATen operator coverage ----------------
    labels_a = [r[0] for r in OP_COVERAGE_ROWS][::-1]
    have_a = [r[1] for r in OP_COVERAGE_ROWS][::-1]
    tot_a = [r[2] for r in OP_COVERAGE_ROWS][::-1]
    pct_a = [100.0 * h / t for h, t in zip(have_a, tot_a)]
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
    ax1.set_title("(a) ATen op coverage (550 / 686 = 80.2%)", fontsize=7.9,
                  fontweight="medium", loc="left", pad=9)

    ax1.axvline(80.2, color=PALETTE["ref"], ls="--", lw=0.75, zorder=1)

    # ---------------- Panel (b): Decode dispatches per layer ----------------
    labels_b = [r[0] for r in DECODE_DISPATCH_ROWS][::-1]
    eager_pl = [r[2] / r[1] for r in DECODE_DISPATCH_ROWS][::-1]
    ind_pl = [r[3] / r[1] for r in DECODE_DISPATCH_ROWS][::-1]
    full_pl = [r[4] / r[1] for r in DECODE_DISPATCH_ROWS][::-1]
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
        ax1.text(
            103.5,
            yi,
            f"{h}/{t}",
            va="center",
            ha="left",
            fontsize=7.0,
            color=PALETTE["ink"],
            zorder=5,
        )

    ax1.text(76.5, 0.0, "overall 80.2%", fontsize=6.4, color=PALETTE["axis"],
             ha="right", va="center", zorder=4)

    # Panel (b) grouped horizontal stadium pill bars
    bar_h = 5.4
    dy = 0.22
    for yi, e_val, i_val, f_val in zip(y_b, eager_pl, ind_pl, full_pl):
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
        Line2D([0], [0], color=PALETTE["coral"], lw=5.0, solid_capstyle="round", label="Inductor WGSL only (b)"),
        Line2D([0], [0], color=PALETTE["orange"], lw=5.0, solid_capstyle="round", label="Native WebGPU (a) / Full torch.compile (b)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=3,
        frameon=False,
        fontsize=7.2,
        handlelength=1.4,
        columnspacing=1.1,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor=PALETTE["white"])
    plt.close(fig)


def main() -> None:
    build_architecture_figure(OUT_DIR / "fig_architecture.pdf")
    build_evaluation_figure(OUT_DIR / "fig_evaluation.pdf")
    print("Generated:", OUT_DIR / "fig_architecture.pdf", OUT_DIR / "fig_evaluation.pdf")


if __name__ == "__main__":
    main()
