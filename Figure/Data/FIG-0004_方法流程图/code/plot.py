"""FIG-0004: method schematic, generic version (v7 visual polish).

Layout language: three pale section bands (a teacher/distillation,
b structure identification, c reconstruction), white cards holding one
*schematic* object each, bold arrows, italic captions.

Every card shows a mechanism, not a result: the domain and its collocation
points, a network, a weight matrix, a dendrogram, a tie pattern, an output
field, a modal support, an antisymmetrisation operator, a constrained
architecture. No case-specific data, no numbers — those belong to the field-map
and table figures. The caption states this explicitly.

v7 polish (visual only, no scientific change): neutral section backgrounds so
that SECONDARY (W-RM) and PRIMARY (S-RM) are the only semantic colours; lettered
section chips; larger type for NC print; unified arrow hierarchy.

Canvas is 159.2 mm = the manuscript \textwidth, inserted at scale 1.0, so every
label prints at its true point size.
Run with the light-chart Python env.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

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
PRIMARY = role("primary")       # S-RM
SECONDARY = role("secondary")   # W-RM

# Neutral, near-identical section fills: the two semantic hues are reserved for
# the two extraction branches (SECONDARY = W-RM, PRIMARY = S-RM).  This removes
# the competing pink/yellow/blue band colours of the previous version.
A_BG = "#F5F7F9"
B_BG = "#F7F8FA"
C_BG = "#F4F6F8"
CARD_EDGE = "#D3DAE1"
HAIR = "#E4E7EA"
PALE = "#CDD5DD"
INK_SOFT = "#3A4149"

W_MM, H_MM = 159.2, 112.0

A_Y0, A_Y1 = 0.752, 0.980
B_Y0, B_Y1 = 0.330, 0.732
C_Y0, C_Y1 = 0.014, 0.290

FS_SEC, FS_TITLE, FS_BOX, FS_SUB, FS_NOTE = 8.8, 7.9, 7.6, 7.2, 7.0


# --------------------------------------------------------------------- atoms
def section(ax, y0, y1, label, title, fc, chip=INK_SOFT):
    ax.add_patch(FancyBboxPatch(
        (0.020, y0), 0.960, y1 - y0,
        boxstyle="round,pad=0,rounding_size=0.012",
        linewidth=0, edgecolor="none", facecolor=fc, zorder=0.2, clip_on=False,
    ))
    yc = y1 - 0.020
    ax.scatter([0.037], [yc], s=180, c=chip, linewidths=0, zorder=3,
               clip_on=False)
    ax.text(0.037, yc, label, fontsize=FS_SEC, fontweight="bold",
            va="center", ha="center", color="white", zorder=4, clip_on=False)
    ax.text(0.057, yc, title, fontsize=FS_TITLE, fontweight="bold",
            va="center", ha="left", color=INK, clip_on=False)


def card(ax, x0, x1, y0, y1, pad=0.011, ec=CARD_EDGE):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0,rounding_size=0.007",
        linewidth=0.7, edgecolor=ec, facecolor="white", zorder=0.6,
        clip_on=False,
    ))
    return [x0 + pad, y0 + pad, (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad]


def caption(ax, xc, y, text, color=None, weight=None):
    ax.text(xc, y, text, fontsize=FS_NOTE, style="italic",
            color=color if color else MUTED,
            fontweight=weight, ha="center", va="center", clip_on=False)


def box(ax, x0, x1, yc, h, title, sub=None, fc="white", ec=INK, tc=INK,
        lw=0.8, fs=FS_BOX, sub_fs=FS_SUB):
    ax.add_patch(FancyBboxPatch(
        (x0, yc - h / 2), x1 - x0, h,
        boxstyle="round,pad=0,rounding_size=0.009",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2, clip_on=False,
    ))
    xm = (x0 + x1) / 2
    if sub is None:
        ax.text(xm, yc, title, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold", zorder=3, clip_on=False)
    else:
        ax.text(xm, yc + 0.013, title, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold", zorder=3, clip_on=False)
        ax.text(xm, yc - 0.014, sub, ha="center", va="center", fontsize=sub_fs,
                color=MUTED, zorder=3, clip_on=False)


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=0.9, scale=9):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=scale,
        linewidth=lw, color=color, zorder=1, shrinkA=0, shrinkB=0, clip_on=False,
    ))


def fork(ax, x_c, bar_y, x_to, y_arrive, color, r=0.012, lw=1.5):
    """Horizontal run from the fork centre, rounded elbow, vertical drop."""
    k = 0.5523 * r
    sg = 1.0 if x_to > x_c else -1.0
    run = MPath(
        [(x_c, bar_y), (x_to - sg * r, bar_y),
         (x_to - sg * (r - k), bar_y), (x_to, bar_y - k), (x_to, bar_y - r)],
        [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
    )
    ax.add_patch(PathPatch(run, fill=False, lw=lw, edgecolor=color,
                           capstyle="butt", joinstyle="round", zorder=1,
                           clip_on=False))
    arrow(ax, x_to, bar_y - r, x_to, y_arrive, color, lw=lw, scale=13)


def bare(ax_in):
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for s in ax_in.spines.values():
        s.set_visible(False)
    ax_in.set_facecolor("none")


# ------------------------------------------------------------------- icons
def net_icon(axi, layers, color=INK, s=5.0, lw=0.45, x0=0.06, x1=0.94,
             y0=0.10, y1=0.90, span=0.80):
    xs = np.linspace(x0, x1, len(layers))
    cx = (y0 + y1) / 2
    pos = []
    for xv, k in zip(xs, layers):
        if k == 1:
            ys = [cx]
        else:
            step = span * (y1 - y0) / (k - 1)
            ys = np.linspace(cx - step * (k - 1) / 2, cx + step * (k - 1) / 2, k)
        pos.append([(xv, yv) for yv in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for (x1_, y1_) in a:
            for (x2_, y2_) in b:
                axi.plot([x1_, x2_], [y1_, y2_], color=color, lw=lw,
                         alpha=0.22, zorder=1, solid_capstyle="round")
    for grp in pos:
        gx, gy = zip(*grp)
        axi.scatter(gx, gy, s=s, c=color, linewidths=0, zorder=2)
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)


def domain_icon(axi):
    """A computational domain holding observations and collocation points."""
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    axi.add_patch(FancyBboxPatch(
        (0.06, 0.12), 0.84, 0.76, boxstyle="round,pad=0,rounding_size=0.04",
        linewidth=0.7, edgecolor=MUTED, facecolor="none", zorder=1))
    rng = np.random.default_rng(3)
    cxx, cyy = np.meshgrid(np.linspace(0.16, 0.80, 6), np.linspace(0.22, 0.78, 4))
    axi.scatter(cxx.ravel(), cyy.ravel(), s=1.1, c=MUTED, alpha=0.55,
                linewidths=0, zorder=2)
    ox, oy = 0.16 + 0.64 * rng.random(7), 0.22 + 0.56 * rng.random(7)
    axi.scatter(ox, oy, s=7.0, c=INK, linewidths=0, zorder=3)


def weight_icon(axi):
    """A weight matrix: no block structure, which is the point."""
    rng = np.random.default_rng(11)
    w = np.abs(rng.standard_normal((12, 12))) * np.exp(rng.uniform(-2.2, 0, (12, 12)))
    axi.imshow(w / w.max(), cmap="Greys", vmin=0, vmax=1, aspect="auto",
               interpolation="nearest", extent=(0.02, 0.98, 0.10, 0.90))
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)


def dendro_icon(axi, color):
    """A dendrogram: which weights are merged, and in what order."""
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    ys = np.linspace(0.10, 0.90, 8)
    nodes = [(0.97, y) for y in ys]

    def join(i, j, xv):
        (xi, yi), (xj, yj) = nodes[i], nodes[j]
        axi.plot([xi, xv], [yi, yi], color=color, lw=0.6, solid_capstyle="butt")
        axi.plot([xv, xv], [yi, yj], color=color, lw=0.6, solid_capstyle="butt")
        axi.plot([xj, xv], [yj, yj], color=color, lw=0.6, solid_capstyle="butt")
        nodes.append((xv, (yi + yj) / 2))

    for i, xv in ((0, 0.80), (2, 0.78), (4, 0.82), (6, 0.74)):
        join(i, i + 1, xv)
    join(8, 9, 0.54)
    join(10, 11, 0.52)
    join(12, 13, 0.26)


def tie_icon(axi, color):
    """A 4x4 weight grid with two groups merged into one shared parameter."""
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    n = 4
    x0, y0, span = 0.14, 0.12, 0.72
    step = span / n
    for i in range(n + 1):
        axi.plot([x0 + step * i] * 2, [y0, y0 + span], color=HAIR,
                 lw=0.6, zorder=1)
        axi.plot([x0, x0 + span], [y0 + step * i] * 2, color=HAIR,
                 lw=0.6, zorder=1)
    for cxc, cyc, w, h in ((0, 2, 2, 1), (3, 0, 1, 2)):
        axi.add_patch(FancyBboxPatch(
            (x0 + step * cxc + 0.006, y0 + step * cyc + 0.006),
            step * w - 0.012, step * h - 0.012,
            boxstyle="round,pad=0,rounding_size=0.012",
            linewidth=1.0, edgecolor=color, facecolor=color, alpha=0.55,
            zorder=2))
    axi.text(0.5, 0.975, r"$w_{ij}=w_{kl}$", ha="center", va="top",
             fontsize=6.2, color=color)


def field_icon(axi):
    """The student output, the object the spectral branch reads."""
    x = np.linspace(-1, 1, 240)
    u = (np.sin(np.pi * x) * np.exp(-0.55 * (x + 1))
         + 0.34 * np.sin(3 * np.pi * x) * np.exp(-0.30 * (x + 1)))
    u = u / np.abs(u).max() * 0.84
    axi.axhline(0, color=HAIR, lw=0.6, zorder=1)
    axi.plot(x, u, color=INK, lw=1.0, zorder=2)
    axi.set_xlim(-1.04, 1.04)
    axi.set_ylim(-1.0, 1.0)


def spectrum_icon(axi, color):
    """Modal amplitudes with a support cut-off: keep the few that matter."""
    mag = np.array([1.0, 0.72, 0.46, 0.30, 0.13, 0.08, 0.05, 0.035, 0.02, 0.014])
    keep = 4
    xs = np.arange(len(mag))
    axi.bar(xs, mag, width=0.64,
            color=[color if i < keep else PALE for i in xs], linewidth=0)
    axi.axhline(0.20, color=MUTED, lw=0.6, ls=(0, (2, 1.6)), zorder=3)
    axi.set_xlim(-0.75, len(mag) - 0.25)
    axi.set_ylim(0, 1.12)


def antisym_icon(axi, color):
    """f(x) = 1/2 [g(x) - g(-x)]: two mirrored inputs, one net, one subtraction."""
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    axi.text(0.05, 0.72, r"$x$", fontsize=6.4, ha="center", va="center", color=INK)
    axi.text(0.05, 0.28, r"$-x$", fontsize=6.4, ha="center", va="center", color=INK)
    axi.add_patch(FancyBboxPatch(
        (0.24, 0.26), 0.26, 0.48, boxstyle="round,pad=0,rounding_size=0.03",
        linewidth=0.8, edgecolor=color, facecolor="white", zorder=2))
    axi.text(0.37, 0.50, r"$g$", fontsize=7.0, ha="center", va="center", color=color)
    for yfrom, yto in ((0.72, 0.62), (0.28, 0.38)):
        axi.add_patch(FancyArrowPatch((0.09, yfrom), (0.23, yto), arrowstyle="-|>",
                                      mutation_scale=5, lw=0.7, color=color, zorder=1))
    axi.add_patch(FancyArrowPatch((0.50, 0.62), (0.65, 0.55), arrowstyle="-|>",
                                  mutation_scale=5, lw=0.7, color=color, zorder=1))
    axi.add_patch(FancyArrowPatch((0.50, 0.38), (0.65, 0.45), arrowstyle="-|>",
                                  mutation_scale=5, lw=0.7, color=color, zorder=1))
    axi.add_patch(plt.Circle((0.70, 0.50), 0.055, fill=False, lw=0.7,
                             edgecolor=color, zorder=2))
    axi.text(0.70, 0.50, r"$-$", fontsize=7.0, ha="center", va="center", color=color)
    axi.add_patch(FancyArrowPatch((0.755, 0.50), (0.90, 0.50), arrowstyle="-|>",
                                  mutation_scale=5, lw=0.7, color=color, zorder=1))
    axi.text(0.93, 0.50, r"$f$", fontsize=6.6, ha="left", va="center", color=INK)


def constrain_icon(axi, color):
    """Student architecture with the extracted structure wired in as a layer."""
    net_icon(axi, [2, 5, 4, 2], color=INK, s=3.0, x0=0.00, x1=0.33,
             y0=0.14, y1=0.86, span=0.86)
    axi.add_patch(FancyArrowPatch((0.35, 0.50), (0.44, 0.50), arrowstyle="-|>",
                                  mutation_scale=6, lw=0.7, color=MUTED, zorder=1))
    axi.add_patch(FancyBboxPatch(
        (0.46, 0.24), 0.24, 0.52, boxstyle="round,pad=0,rounding_size=0.03",
        linewidth=0.9, edgecolor=color, facecolor=color, alpha=0.22, zorder=2))
    axi.text(0.58, 0.50, r"$\mathcal{S}$", fontsize=7.4, ha="center",
             va="center", color=color, zorder=3)
    axi.add_patch(FancyArrowPatch((0.72, 0.50), (0.80, 0.50), arrowstyle="-|>",
                                  mutation_scale=6, lw=0.7, color=MUTED, zorder=1))
    xv = np.linspace(0.82, 1.0, 60)
    yv = 0.50 + 0.26 * np.sin((xv - 0.82) / 0.18 * 2.6 * np.pi) * 0.9
    axi.plot(xv, yv, color=INK, lw=0.9, solid_capstyle="round", zorder=3)


def finetune_icon(axi):
    """True labels re-enter the network; a few weights are the ones updated."""
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    lx = np.repeat(np.linspace(0.06, 0.30, 3), 3)
    ly = np.tile(np.linspace(0.24, 0.76, 3), 3)
    axi.scatter(lx, ly, s=5.0, c=MUTED, linewidths=0, alpha=0.85, zorder=2)
    axi.add_patch(FancyArrowPatch((0.34, 0.50), (0.42, 0.50), arrowstyle="-|>",
                                  mutation_scale=6, lw=0.7, color=MUTED, zorder=1))
    net_icon(axi, [2, 4, 3, 1], color=INK, s=3.0, x0=0.46, x1=0.90,
             y0=0.16, y1=0.84, span=0.80)
    axi.text(0.955, 0.50, r"$\theta$", fontsize=6.6, ha="center", va="center",
             color=MUTED)


with figure_style(project=str(STYLE), lang="en"):
    plt.rcParams["path.snap"] = False
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    section(ax, A_Y0, A_Y1, "a", "Teacher training and distillation", A_BG,
            chip=MUTED)
    section(ax, B_Y0, B_Y1, "b", "Structure identification", B_BG,
            chip=INK_SOFT)
    section(ax, C_Y0, C_Y1, "c", "Reconstruction and evaluation", C_BG,
            chip=MUTED)

    # ---------------- a: domain -> teacher -> distillation -> student ------
    a_top, a_bot = 0.934, 0.786
    a_cy = (a_top + a_bot) / 2
    r_dom = card(ax, 0.040, 0.400, a_bot, a_top)
    r_stu = card(ax, 0.600, 0.960, a_bot, a_top)
    box(ax, 0.432, 0.568, a_cy, 0.098, "Distillation",
        r"soft labels $+\,L_2$", fc="#EAF1FA", ec=PRIMARY, tc=INK,
        lw=1.1, fs=FS_BOX, sub_fs=FS_SUB)
    arrow(ax, 0.400, a_cy, 0.432, a_cy, color=INK_SOFT, lw=1.1, scale=10)
    arrow(ax, 0.568, a_cy, 0.600, a_cy, color=INK_SOFT, lw=1.1, scale=10)

    ax_d = fig.add_axes(r_dom)
    bare(ax_d)
    domain_icon(ax_d)

    ax_s = fig.add_axes(r_stu)
    bare(ax_s)
    net_icon(ax_s, [3, 4, 4, 2], color=INK, s=4.0, x0=0.10, x1=0.90,
             y0=0.10, y1=0.90, span=0.82)

    caption(ax, (0.040 + 0.400) / 2, 0.768,
            "(sparse observations, collocation points)")
    caption(ax, (0.600 + 0.960) / 2, 0.768, "(compact distilled student)")

    # ---------------- b: two representations -------------------------------
    b_top, b_bot = 0.628, 0.372
    W1 = (0.040, 0.171)
    W2 = (0.189, 0.320)
    W3 = (0.338, 0.470)
    S1 = (0.530, 0.661)
    S2 = (0.679, 0.810)
    S3 = (0.828, 0.960)
    for cxx in (W1, W2, W3):
        card(ax, *cxx, b_bot, b_top, ec=SECONDARY)
    for cxx in (S1, S2, S3):
        card(ax, *cxx, b_bot, b_top, ec=PRIMARY)

    # neutral trunk out of the distillation box, then a coloured fork
    ax.plot([0.500, 0.500], [a_cy - 0.049, 0.678], color=INK_SOFT, lw=2.2,
            solid_capstyle="butt", zorder=1, clip_on=False)
    fork(ax, 0.500, 0.678, (W1[0] + W1[1]) / 2, b_top, SECONDARY, lw=1.6)
    fork(ax, 0.500, 0.678, (S1[0] + S1[1]) / 2, b_top, PRIMARY, lw=1.6)

    for a_, b_, col in ((W1, W2, SECONDARY), (W2, W3, SECONDARY),
                        (S1, S2, PRIMARY), (S2, S3, PRIMARY)):
        arrow(ax, a_[1], 0.500, b_[0], 0.500, col, lw=0.8, scale=7)

    ax_w = fig.add_axes([W1[0] + 0.011, b_bot + 0.011,
                         (W1[1] - W1[0]) - 0.022, (b_top - b_bot) - 0.022])
    bare(ax_w)
    weight_icon(ax_w)

    ax_dn = fig.add_axes([W2[0] + 0.011, b_bot + 0.011,
                          (W2[1] - W2[0]) - 0.022, (b_top - b_bot) - 0.022])
    bare(ax_dn)
    dendro_icon(ax_dn, SECONDARY)

    ax_ti = fig.add_axes([W3[0] + 0.009, b_bot + 0.009,
                          (W3[1] - W3[0]) - 0.018, (b_top - b_bot) - 0.018])
    bare(ax_ti)
    tie_icon(ax_ti, SECONDARY)

    ax_fd = fig.add_axes([S1[0] + 0.011, b_bot + 0.011,
                          (S1[1] - S1[0]) - 0.022, (b_top - b_bot) - 0.022])
    bare(ax_fd)
    field_icon(ax_fd)

    ax_sp = fig.add_axes([S2[0] + 0.011, b_bot + 0.011,
                          (S2[1] - S2[0]) - 0.022, (b_top - b_bot) - 0.022])
    bare(ax_sp)
    spectrum_icon(ax_sp, PRIMARY)

    ax_as = fig.add_axes([S3[0] + 0.011, b_bot + 0.011,
                          (S3[1] - S3[0]) - 0.022, (b_top - b_bot) - 0.022])
    bare(ax_as)
    antisym_icon(ax_as, PRIMARY)

    caption(ax, (W1[0] + W3[1]) / 2, 0.352,
            "(W-RM: order $|w|$, then tie)", color=SECONDARY, weight="bold")
    caption(ax, (S1[0] + S3[1]) / 2, 0.352,
            "(S-RM: keep support, then constrain)", color=PRIMARY, weight="bold")

    # ---------------- c: impose, finetune, evaluate ------------------------
    c_top, c_bot = 0.238, 0.068
    c1 = (0.040, 0.330)
    c2 = (0.355, 0.645)
    c3 = (0.670, 0.960)
    for cxx in (c1, c2, c3):
        card(ax, *cxx, c_bot, c_top)
    arrow(ax, c1[1], 0.153, c2[0], 0.153, color=INK_SOFT, lw=1.1, scale=10)
    arrow(ax, c2[1], 0.153, c3[0], 0.153, color=INK_SOFT, lw=1.1, scale=10)

    ax_c1 = fig.add_axes([c1[0] + 0.013, c_bot + 0.011,
                          (c1[1] - c1[0]) - 0.026, (c_top - c_bot) - 0.022])
    bare(ax_c1)
    constrain_icon(ax_c1, PRIMARY)

    ax_c2 = fig.add_axes([c2[0] + 0.010, c_bot + 0.011,
                          (c2[1] - c2[0]) - 0.020, (c_top - c_bot) - 0.022])
    bare(ax_c2)
    finetune_icon(ax_c2)

    items = ("held-out error", "transfer error",
             r"symmetry residual $\mathcal{S}[f]-f$")
    dot_colors = (MUTED, MUTED, PRIMARY)
    for i, s in enumerate(items):
        yv = 0.196 - i * 0.046
        ax.scatter([0.697], [yv], s=15, marker="s", c=dot_colors[i],
                   linewidths=0, zorder=3, clip_on=False)
        ax.text(0.713, yv, s, fontsize=FS_SUB, color=INK, ha="left",
                va="center", clip_on=False)

    caption(ax, (c1[0] + c1[1]) / 2, 0.046, "(structure imposed)")
    caption(ax, (c2[0] + c2[1]) / 2, 0.046, "(finetune on true labels)")
    caption(ax, (c3[0] + c3[1]) / 2, 0.046, "(three protocols)")

    # b -> c
    arrow(ax, 0.500, B_Y0, 0.500, C_Y1, INK_SOFT, lw=2.2, scale=16)

    try:
        save_figure(
            fig,
            str(OUT),
            size_mm=(W_MM, H_MM),
            formats=("pdf", "svg", "png"),
            axes=[],
            source_data=None,
            source_files={
                "code": str(Path(__file__).resolve()),
            },
        )
    except ModuleNotFoundError as exc:
        Path(f"{OUT}.qa.json").write_text(
            '{"automated_status": "PARTIAL", "note": "final-file audit skipped: '
            f'{exc}"' + "}\n"
        )
        print(f"WARN: export audit skipped ({exc})")
    plt.close(fig)
print("FIG-0004 exported")
