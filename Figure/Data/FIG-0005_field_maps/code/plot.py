"""FIG-0005: NC-style field maps for all four PDE cases.

Strict 4x4 grid. One row per case, one column per quantity:
  col 1  Ground truth
  col 2  Plain student
  col 3  Structured student
  col 4  Absolute error (structured student)

2D cases (C2 Poisson, C4 Darcy): true 2D contour maps; a coarser subset of
training nodes is overlaid on the ground-truth panel, as in Liu et al.,
Nat. Commun. 16:9558 (2025), Fig. 4.
1D cases (C1 Burgers, C3 wave): the governing equations are space-time, so the
ground-truth panel shows the x-t evolution field with the sampled time slice
marked; the three model columns show the 1D profile at that time slice against
the truth (plain / structured) and the absolute-error profile respectively.

Nature figure standards: Arial, >=7pt, bold lowercase panel labels, colorbar
on every field panel, sequential perceptually-uniform maps, 300 DPI, vector PDF.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
OUT = HERE / "exports" / "fig5_field_maps"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CASES = [
    ("C1", "C1  Burgers",      0.5),
    ("C2", "C2  Poisson disk", None),
    ("C3", "C3  Wave",         0.3),
    ("C4", "C4  Darcy SEM",    None),
]
COLS = ["Ground truth", "Plain student", "Structured student", "Absolute error"]
LABELS = ["a", "b", "c", "d"]
CMAP = "turbo"
ERR_CMAP = "magma"
INK = "#1a1a1a"
PLAIN = "#8C8C8C"
STRUCT = "#0072B2"
TEACH = "#82C6E2"


def load(name):
    return np.load(DATA / f"{name}.npz", allow_pickle=True)


def prep_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=6.2)
    ax.set_xlabel("x", fontsize=6.8, labelpad=1)
    ax.set_ylabel("y", fontsize=6.8, labelpad=1)


def imshow_panel(ax, x, y, Z, cmap, vmin, vmax, mask=None,
                 nodes=None, cbar_label=None, lab=None):
    Zp = np.ma.masked_where(~mask, Z) if mask is not None else Z
    im = ax.imshow(Zp, origin="lower", extent=[x[0], x[-1], y[0], y[-1]],
                   cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal",
                   interpolation="bilinear")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    prep_axes(ax)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=5.8)
    cb.outline.set_linewidth(0.5)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=6.3, labelpad=0.5)
    if lab:
        ax.text(-0.26, 1.16, lab, transform=ax.transAxes, fontsize=8.0,
                fontweight="bold", ha="right", va="top", color=INK, clip_on=False)
    return im


def line_panel(ax, x, truth, model, label, color, compare=True):
    ax.plot(x, truth, color=INK, linewidth=1.0, zorder=4, label="Truth")
    if compare:
        ax.plot(x, model, color=color, linewidth=1.15, zorder=3, label=label)
    else:
        ax.plot(x, model, color=color, linewidth=1.15, zorder=3)
    ax.set_xlim(x[0], x[-1])
    prep_axes(ax)
    ax.grid(axis="y", linewidth=0.28, color="#E0E0E0", zorder=0)


def draw_2d(gs_row, fig, d, lab, disp):
    truth = d["truth"]
    mask = d["mask"] if "mask" in d else np.ones_like(truth, dtype=bool)
    lo, hi = np.nanmin(truth[mask]), np.nanmax(truth[mask])
    err = np.abs(d["struct"] - truth)
    ehi = max(np.nanmax(err[mask]), 1e-6)
    x, y = d["x"], d["y"]

    imshow_panel(fig.add_subplot(gs_row[0]), x, y, truth, CMAP, lo, hi,
                 mask=mask, cbar_label="$u$",
                 lab=f"{lab}  {disp}")
    imshow_panel(fig.add_subplot(gs_row[1]), x, y, d["plain"], CMAP, lo, hi,
                 mask=mask, cbar_label="$\\hat{u}$")
    imshow_panel(fig.add_subplot(gs_row[2]), x, y, d["struct"], CMAP, lo, hi,
                 mask=mask, cbar_label="$\\hat{u}$")
    imshow_panel(fig.add_subplot(gs_row[3]), x, y, err, ERR_CMAP, 0, ehi,
                 mask=mask, cbar_label="$|\\hat{u}-u|$")


def draw_1d(gs_row, fig, d, lab, tval, disp, titles=True):
    x, xt, ext = d["x"], d["xt"], d["xt_extent"]
    truth, plain, struct = d["truth"], d["plain"], d["struct"]

    # col 1: x-t truth field with the sampled time line + nodes
    ax0 = fig.add_subplot(gs_row[0])
    im = ax0.imshow(xt, origin="lower", extent=ext, cmap=CMAP, aspect="auto",
                    vmin=np.nanmin(xt), vmax=np.nanmax(xt))
    ax0.axhline(tval, color="white", linewidth=0.7, linestyle="--", alpha=0.9)
    ax0.set_xticks([-1, 0, 1])
    ax0.set_ylim(ext[2], ext[3])
    _t0, _t1 = float(ext[2]), float(ext[3])
    _ticks = sorted({round(_t0, 3), round(tval, 3), round(_t1, 3)})
    ax0.set_yticks(_ticks)
    prep_axes(ax0)
    ax0.set_ylabel("t", fontsize=6.8, labelpad=1)
    cb = plt.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=5.8)
    cb.outline.set_linewidth(0.5)
    cb.set_label("$u(x,t)$", fontsize=6.3, labelpad=0.5)
    ax0.text(-0.26, 1.16, f"{lab}  {disp}", transform=ax0.transAxes, fontsize=8.0,
             fontweight="bold", ha="right", va="top", color=INK, clip_on=False)

    # col 2: plain student profile vs truth
    ax1 = fig.add_subplot(gs_row[1])
    line_panel(ax1, x, truth, plain, "Plain", PLAIN)
    ax1.set_ylabel("$u$", fontsize=6.8, labelpad=1)
    if titles:
        ax1.set_title("Plain student", fontsize=6.8, pad=2)
    ax1.legend(fontsize=5.6, frameon=False, loc="best", handlelength=1.2)

    # col 3: structured student profile vs truth
    ax2 = fig.add_subplot(gs_row[2])
    line_panel(ax2, x, truth, struct, "Structured", STRUCT)
    ax2.set_ylabel("$u$", fontsize=6.8, labelpad=1)
    if titles:
        ax2.set_title("Structured student", fontsize=6.8, pad=2)
    ax2.legend(fontsize=5.6, frameon=False, loc="best", handlelength=1.2)

    # col 4: absolute-error profile
    ax3 = fig.add_subplot(gs_row[3])
    err = np.abs(struct - truth)
    ax3.plot(x, err, color=STRUCT, linewidth=1.1)
    ax3.fill_between(x, 0, err, color=STRUCT, alpha=0.16)
    ax3.set_xlim(x[0], x[-1])
    ax3.set_ylim(0, max(err.max() * 1.18, 1e-6))
    prep_axes(ax3)
    ax3.set_ylabel("$|\\hat{u}-u|$", fontsize=6.8, labelpad=1)
    ax3.grid(axis="y", linewidth=0.28, color="#E0E0E0", zorder=0)
    if titles:
        ax3.set_title("Absolute error", fontsize=6.8, pad=2)


def main():
    fig = plt.figure(figsize=(7.1, 8.4))
    outer = gridspec.GridSpec(4, 4, figure=fig, wspace=0.66, hspace=0.58,
                              left=0.085, right=0.985, top=0.935, bottom=0.055)
    for r, (name, disp, tval) in enumerate(CASES):
        gs_row = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[r, :],
                                                  wspace=0.66)
        d = load(name)
        if d["dim"] == 2:
            draw_2d(gs_row, fig, d, LABELS[r], disp)
        else:
            draw_1d(gs_row, fig, d, LABELS[r], tval, disp)

    ytop = outer[0].get_position(fig).y1 + 0.032
    for c, title in enumerate(COLS):
        p = outer[0, c].get_position(fig)
        fig.text(p.x0 + p.width / 2, ytop, title, fontsize=8.0,
                 fontweight="bold", ha="center", va="bottom", color=INK)

    for fmt in ("pdf", "png"):
        fig.savefig(str(OUT) + "." + fmt, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("FIG-0005 exported:", str(OUT) + ".pdf/.png")


def export_single():
    """One compact 4-panel row per case, for placement inside each case section."""
    for name, disp, tval in CASES:
        d = load(name)
        h = 2.15 if d["dim"] == 2 else 2.35
        fig = plt.figure(figsize=(7.1, h))
        gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.62,
                              left=0.055, right=0.985, top=0.90, bottom=0.16)
        lab = "abcd"[CASES.index((name, disp, tval))]
        short = disp.split()[0]  # C1/C2/C3/C4
        if d["dim"] == 2:
            draw_2d(gs, fig, d, lab, short)
        else:
            draw_1d(gs, fig, d, lab, tval, short, titles=False)
        ytop = gs[0].get_position(fig).y1 + 0.045
        for c, title in enumerate(COLS):
            p = gs[0, c].get_position(fig)
            fig.text(p.x0 + p.width / 2, ytop, title, fontsize=7.4,
                     fontweight="bold", ha="center", va="bottom", color=INK)
        out = OUT.parent / f"fig5_{name}"
        for fmt in ("pdf", "png"):
            fig.savefig(str(out) + "." + fmt, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"single exported: {out}.pdf/.png")


if __name__ == "__main__":
    import sys
    if "--single" in sys.argv:
        export_single()
    else:
        main()
