"""FIG-0004: method schematic (teacher -> distill -> extract -> reconstruct -> evaluate).

Nature-style two-branch workflow: W-RM (weight space) vs S-RM (spectral space).
Run with the light-chart Python env (matplotlib 3.8.4).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[2]
sys.path.insert(0, "/Users/gyh/.workbuddy/skills/light-chart/scripts")
from editorial import figure_style
from publication import save_figure
from project_style import role

STYLE = BASE / "Figure" / "project-style.json"
OUT = HERE / "exports" / "fig4_method_schematic"

INK = role("ink")
MUTED = role("muted")
PRIMARY = role("primary")       # S-RM branch
SECONDARY = role("secondary")   # W-RM branch
ACCENT = role("accent")
PALE = role("pale")
MISSING = role("missing")

BOX_W, BOX_H = 0.20, 0.16


def box(ax, x, y, text, fc, ec, tc=INK, fs=6.6, bold=False):
    p = FancyBboxPatch(
        (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", zorder=3,
            linespacing=1.15)
    return p


def arrow(ax, x1, y1, x2, y2, color=MUTED, style="-|>", lw=1.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                        mutation_scale=8, linewidth=lw, color=color, zorder=1)
    ax.add_patch(a)


with figure_style(project=str(STYLE), lang="en"):
    fig = plt.figure(figsize=(183 / 25.4, 100 / 25.4))
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------- panel label ----------
    ax.text(0.005, 0.985, "a", transform=ax.transAxes, fontsize=9,
            fontweight="bold", color=INK, va="top", ha="left")

    # ---------- shared front: teacher + distillation ----------
    y_main = 0.72
    box(ax, 0.09, y_main, "Teacher PINN\n$\\mathcal{J}_T$ (physics loss)", PALE, INK, fs=6.8)
    box(ax, 0.36, y_main, "Distillation\nsoft labels + $L_2$", PALE, INK, fs=6.8)
    arrow(ax, 0.09 + BOX_W / 2, y_main, 0.36 - BOX_W / 2, y_main, MUTED)

    ax.text(0.50, 0.93, "Shared teacher and distillation budget",
            ha="center", va="center", fontsize=7.4, color=INK, fontweight="bold")

    # ---------- split into two branches ----------
    y_w, y_s = 0.44, 0.44

    # branch headers
    ax.text(0.30, 0.555, "WEIGHT SPACE  (W-RM)", ha="center", fontsize=7.0,
            color=SECONDARY, fontweight="bold")
    ax.text(0.72, 0.555, "SPECTRAL SPACE  (S-RM)", ha="center", fontsize=7.0,
            color=PRIMARY, fontweight="bold")

    # W-RM branch (left)
    box(ax, 0.20, y_w, "HAC on $|w_{ij}|$\nparameter tying", "#F2F7F6", SECONDARY, fs=6.5)
    box(ax, 0.42, y_w, "width-20 student\nno hard symmetry", "#F2F7F6", SECONDARY, fs=6.5)
    arrow(ax, 0.09 + BOX_W / 2, y_main, 0.20, y_w + BOX_H / 2 + 0.03, SECONDARY, lw=0.9)
    arrow(ax, 0.20 + BOX_W / 2, y_w, 0.42 - BOX_W / 2, y_w, SECONDARY, lw=0.9)

    # S-RM branch (right)
    box(ax, 0.62, y_s, "FFT of $S_\\phi$\nmodal support", "#EEF3FA", PRIMARY, fs=6.5)
    box(ax, 0.84, y_s, "width-20 student\nhard symmetry $\\mathcal{S}$", "#EEF3FA", PRIMARY, fs=6.5)
    arrow(ax, 0.36 + BOX_W / 2, y_main, 0.62, y_s + BOX_H / 2 + 0.03, PRIMARY, lw=0.9)
    arrow(ax, 0.62 + BOX_W / 2, y_s, 0.84 - BOX_W / 2, y_s, PRIMARY, lw=0.9)

    # ---------- outcomes ----------
    y_out = 0.18
    box(ax, 0.42, y_out, "sym-res high in 4/4\n(can exceed plain)", "#F2F7F6", SECONDARY,
        tc=SECONDARY, fs=6.4, bold=True)
    box(ax, 0.84, y_out, "sym-res $-86$ to $-100\\%$\nMSE up to $+93\\%$", "#EEF3FA", PRIMARY,
        tc=PRIMARY, fs=6.4, bold=True)
    arrow(ax, 0.42, y_w - BOX_H / 2, 0.42, y_out + BOX_H / 2, SECONDARY, lw=0.9)
    arrow(ax, 0.84, y_s - BOX_H / 2, 0.84, y_out + BOX_H / 2, PRIMARY, lw=0.9)

    # evaluation banner
    ax.text(0.50, 0.045, "Finetune on true labels  $\\rightarrow$  held-out / transfer MSE, symmetry residual, compression",
            ha="center", va="center", fontsize=6.6, color=MUTED)

    save_figure(
        fig,
        str(OUT),
        size_mm=(183, 100),
        formats=("pdf", "svg", "png"),
        axes=[],
        source_data=str(HERE / "data" / "fig4_source.csv"),
        source_files={
            "code": str(Path(__file__).relative_to(BASE)),
            "task": str((HERE / "task.json").relative_to(BASE)),
        },
    )
    plt.close(fig)
print("FIG-0004 exported")
