"""Shared Modern Google Material Publication Figure Style helper for paper figures."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch

PALETTE = {
    "orange": "#FF9B42",
    "blue": "#00A7E1",
    "coral": "#F7A072",
    "sand_fill": "#EDDEA4",
    "sand_edge": "#C7A831",
    "burnt": "#D95F02",
    "sage_fill": "#D9E5D6",
    "sage_edge": "#7BA172",
    "card": "#F1F3F4",
    "border": "#DADCE0",
    "ref": "#9AA0A6",
    "muted": "#8C8C8C",
    "axis": "#5F6368",
    "charcoal": "#3C4043",
    "ink": "#202124",
    "white": "#FFFFFF",
}


def apply_google_paper_style() -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans", "DejaVu Sans"],
        "font.monospace": ["Liberation Mono", "DejaVu Sans Mono"],
        "figure.facecolor": PALETTE["white"],
        "axes.facecolor": "none",
        "axes.edgecolor": "none",
        "axes.linewidth": 0,
        "axes.labelcolor": PALETTE["axis"],
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.0,
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlepad": 8.0,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALETTE["white"],
        "grid.linewidth": 0.9,
        "grid.alpha": 1.0,
        "xtick.color": PALETTE["axis"],
        "ytick.color": PALETTE["axis"],
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6.0,
        "ytick.major.pad": 6.0,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.dash_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "legend.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],
    })


def add_rounded_cards(fig, axes, pad_pt: float = 3.5, radius_pt: float = 7.0) -> None:
    """Draw borderless #F1F3F4 rounded cards behind axes in figure inch coordinates.

    Call AFTER subplots_adjust / layout finalization so bounds match final axes.
    """
    fig.canvas.draw()
    fig_w, fig_h = fig.get_size_inches()
    pad, rad = pad_pt / 72.0, radius_pt / 72.0
    for ax in axes if hasattr(axes, "__iter__") else [axes]:
        ax.set_facecolor("none")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        bb = ax.get_position()
        card = FancyBboxPatch(
            (bb.x0 * fig_w, bb.y0 * fig_h),
            bb.width * fig_w,
            bb.height * fig_h,
            boxstyle=f"round,pad={pad},rounding_size={rad}",
            facecolor=PALETTE["card"],
            edgecolor="none",
            transform=fig.dpi_scale_trans,
            zorder=-10,
            clip_on=False,
        )
        fig.patches.append(card)


def draw_pill_bar(
    ax,
    x0: float,
    x1: float,
    y_center: float,
    height_pt: float,
    facecolor: str,
    edgecolor: str = "none",
    lw: float = 0.0,
    alpha: float = 1.0,
    zorder: int = 3,
):
    """Draw a horizontal full-stadium capsule pill bar with isotropic semicircular ends."""
    fig = ax.figure
    inv = fig.dpi_scale_trans.inverted()
    p0 = inv.transform(ax.transData.transform((x0, y_center)))
    p1 = inv.transform(ax.transData.transform((x1, y_center)))
    left, right = min(p0[0], p1[0]), max(p0[0], p1[0])
    w, h = right - left, height_pt / 72.0
    if w <= 1e-6:
        return None
    r = min(h / 2.0, w / 2.0)
    patch = FancyBboxPatch(
        (left, p0[1] - h / 2.0),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        alpha=alpha,
        transform=fig.dpi_scale_trans,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def draw_rounded_box_in(
    fig,
    x_in: float,
    y_in: float,
    w_in: float,
    h_in: float,
    facecolor: str,
    edgecolor: str = "none",
    lw: float = 0.0,
    radius_pt: float = 7.0,
    alpha: float = 1.0,
    zorder: int = 1,
):
    """Draw a rounded rectangle directly in figure-inch coordinates."""
    rad = min(radius_pt / 72.0, w_in / 2.0, h_in / 2.0)
    patch = FancyBboxPatch(
        (x_in, y_in),
        w_in,
        h_in,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        alpha=alpha,
        transform=fig.dpi_scale_trans,
        zorder=zorder,
        clip_on=False,
    )
    fig.patches.append(patch)
    return patch
