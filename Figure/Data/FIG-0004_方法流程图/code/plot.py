"""FIG-0004: method schematic (teacher -> distill -> extract -> reconstruct -> evaluate).

Nature-style two-branch workflow: W-RM (weight space) vs S-RM (spectral space).

Geometry notes (revision 3):
  * canvas is 159.2 mm = the manuscript textwidth (A4, 1 in margins), so the figure is
    inserted at width=\\textwidth with scale 1.0 and every label prints at its true
    point size (>= 7 pt, Nature minimum). Revision 2 was 183 mm wide and lost 14 % of
    its type size when scaled into the column.
  * every box is placed by explicit x-span, so rounded-corner padding cannot make two
    boxes overlap; all artists stay inside [0.03, 0.99] x [0.04, 0.95] so nothing is
    clipped (revision 1 lost the left border of the teacher box and the descenders of
    the bottom banner).
  * both branch arrows leave the *distillation* box (not the teacher box) and the split
    is drawn as an orthogonal fork, so no arrow crosses a branch header.
Run with the light-chart Python env.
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

PALE_W = "#F1F7F5"
PALE_S = "#EEF3FA"

W_MM, H_MM = 159.2, 90.0
BOX_H = 0.150
ROW_TOP, ROW_MID, ROW_OUT = 0.800, 0.480, 0.205
BAR_Y = 0.652            # orthogonal fork bar
HDR_Y = 0.588            # branch headers
BANNER_Y = 0.050

FS_BOX, FS_HDR, FS_NOTE, FS_PANEL = 7.0, 7.2, 6.8, 8.0


def box(ax, x0, x1, y, text, fc, ec, tc=INK, fs=FS_BOX, bold=False):
    """Rounded box defined by its x-span, centred on y."""
    p = FancyBboxPatch(
        (x0, y - BOX_H / 2), x1 - x0, BOX_H,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=2, clip_on=False,
    )
    ax.add_patch(p)
    ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", zorder=3,
            linespacing=1.3, clip_on=False)
    return p


def arrow(ax, x1, y1, x2, y2, color=MUTED, style="-|>", lw=1.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                        mutation_scale=9, linewidth=lw, color=color, zorder=1,
                        shrinkA=0, shrinkB=0, clip_on=False)
    ax.add_patch(a)


def line(ax, x1, y1, x2, y2, color=MUTED, lw=1.0):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=1,
            solid_capstyle="butt", clip_on=False)


with figure_style(project=str(STYLE), lang="en"):
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------- panel label ----------
    ax.text(0.004, 0.955, "a", fontsize=FS_PANEL, fontweight="bold",
            color=INK, va="top", ha="left", clip_on=False)

    # ---------- shared front end: teacher -> distillation ----------
    T0, T1 = 0.120, 0.400
    D0, D1 = 0.480, 0.760
    box(ax, T0, T1, ROW_TOP, "Teacher PINN\n$\\mathcal{J}_T$ (physics loss)", PALE_W, INK)
    box(ax, D0, D1, ROW_TOP, "Distillation\nsoft labels + $L_2$", PALE_W, INK)
    arrow(ax, T1, ROW_TOP, D0, ROW_TOP, MUTED)

    ax.text((T0 + D1) / 2, 0.925, "shared teacher and distillation budget",
            ha="center", va="center", fontsize=FS_NOTE, color=MUTED, clip_on=False)

    # ---------- four extraction / reconstruction boxes ----------
    W1 = (0.030, 0.220)     # W-RM extraction
    W2 = (0.270, 0.460)     # W-RM reconstruction
    S1 = (0.525, 0.715)     # S-RM extraction
    S2 = (0.765, 0.955)     # S-RM reconstruction

    box(ax, *W1, ROW_MID, "HAC on $|w_{ij}|$\nparameter tying", PALE_W, SECONDARY)
    box(ax, *W2, ROW_MID, "width-20 student\nno hard symmetry", PALE_W, SECONDARY)
    box(ax, *S1, ROW_MID, "FFT of $S_\\phi$\nmodal support", PALE_S, PRIMARY)
    box(ax, *S2, ROW_MID, "width-20 student\nhard symmetry $\\mathcal{S}$", PALE_S, PRIMARY)

    # within-branch flow
    arrow(ax, W1[1], ROW_MID, W2[0], ROW_MID, SECONDARY, lw=0.9)
    arrow(ax, S1[1], ROW_MID, S2[0], ROW_MID, PRIMARY, lw=0.9)

    # ---------- orthogonal fork: distillation -> both extraction boxes ----------
    xw = (W1[0] + W1[1]) / 2
    xs = (S1[0] + S1[1]) / 2
    xc = (D0 + D1) / 2
    line(ax, xc, ROW_TOP - BOX_H / 2, xc, BAR_Y, MUTED, lw=1.0)
    line(ax, xw, BAR_Y, xc, BAR_Y, MUTED, lw=1.0)
    arrow(ax, xw, BAR_Y, xw, ROW_MID + BOX_H / 2, SECONDARY, lw=0.9)
    arrow(ax, xs, BAR_Y, xs, ROW_MID + BOX_H / 2, PRIMARY, lw=0.9)

    # ---------- branch headers (above the fork bar, clear of every arrow) ----------
    ax.text((W1[0] + W2[1]) / 2, HDR_Y, "WEIGHT SPACE  (W-RM)", ha="center",
            fontsize=FS_HDR, color=SECONDARY, fontweight="bold", clip_on=False)
    ax.text((S1[0] + S2[1]) / 2, HDR_Y, "SPECTRAL SPACE  (S-RM)", ha="center",
            fontsize=FS_HDR, color=PRIMARY, fontweight="bold", clip_on=False)

    # ---------- outcomes ----------
    O1 = (0.245, 0.485)
    O2 = (0.740, 0.980)
    box(ax, *O1, ROW_OUT, "sym-res not improved\n(4/4 cases; can exceed plain)",
        PALE_W, SECONDARY, tc=SECONDARY, bold=True)
    box(ax, *O2, ROW_OUT, "sym-res $\\downarrow$ 86--100\\%\nMSE up to $+93\\%$",
        PALE_S, PRIMARY, tc=PRIMARY, bold=True)
    arrow(ax, (W2[0] + W2[1]) / 2, ROW_MID - BOX_H / 2,
          (W2[0] + W2[1]) / 2, ROW_OUT + BOX_H / 2, SECONDARY, lw=0.9)
    arrow(ax, (S2[0] + S2[1]) / 2, ROW_MID - BOX_H / 2,
          (S2[0] + S2[1]) / 2, ROW_OUT + BOX_H / 2, PRIMARY, lw=0.9)

    # ---------- evaluation banner ----------
    ax.text(0.5, BANNER_Y,
            "Finetune on true labels  $\\rightarrow$  held-out / transfer MSE, "
            "symmetry residual, compression",
            ha="center", va="center", fontsize=FS_NOTE, color=MUTED, clip_on=False)

    save_figure(
        fig,
        str(OUT),
        size_mm=(W_MM, H_MM),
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
