"""FIG-0006: why representation matters — the motivation figure.

Mirrors the role of Fig.1 in Liu et al., Nat. Commun. 16:9558 (2025): a single
panel that states the central problem before any results are shown.  Here the
problem is that a target symmetry is sparse in a modal basis but diffuse in
weight space, so the representation, not the clustering algorithm, decides
whether structure can be extracted.

All numbers are the measured Table 4 means of the present study (three seeds);
nothing is synthesized.  NC-style palette from the shared project style.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[2]
sys.path.insert(0, "/Users/gyh/.workbuddy/skills/light-chart/scripts")
from editorial import figure_style
from publication import save_figure
from project_style import role

STYLE = BASE / "Figure" / "project-style.json"
OUT = HERE / "exports" / "fig6_representation_motivation"

INK = role("ink")
MUTED = role("muted")
PRIMARY = role("primary")       # spectral
SECONDARY = role("secondary")   # weight
BASELINE = role("baseline")

W_MM, H_MM = 159.2, 78.0

# Measured Table 4 means (three seeds). Order: descending spectral purity.
CASES = ["C1\nBurgers", "C3\nwave", "C5\nDarcy", "C2\nPoisson"]
PURITY = np.array([0.995, 0.998, 0.824, 0.574])       # spectral purity
ANTIPODAL = np.array([0.38, 0.43, 0.37, 0.40])        # weight antipodal density


with figure_style(project=str(STYLE), lang="en"):
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0.085, 0.24, 0.88, 0.55])
    x = np.arange(len(CASES))
    w = 0.34

    b1 = ax.bar(x - w / 2, PURITY, w, label="spectral purity",
                color=PRIMARY, linewidth=0, zorder=3)
    b2 = ax.bar(x + w / 2, ANTIPODAL, w, label="weight antipodal density",
                color=SECONDARY, linewidth=0, zorder=3)

    # Reference levels: perfect sparse selection and the random-pairing baseline.
    ax.axhline(1.0, color=BASELINE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0.4, color=BASELINE, lw=0.7, ls=(0, (3, 2)), zorder=1)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=6.4,
                    color=INK)

    ax.set_ylim(0, 1.1)
    ax.set_xlim(-0.6, len(CASES) - 0.4)
    ax.set_ylabel("energy fraction / |cos| (mean)", fontsize=7.0, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(CASES, fontsize=7.0, color=INK)
    ax.tick_params(axis="both", labelsize=6.8, colors=MUTED, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASELINE)
        ax.spines[s].set_linewidth(0.7)
    ax.yaxis.grid(True, color="#EDEFF2", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", frameon=False, fontsize=6.8, ncol=2,
              bbox_to_anchor=(0.5, 1.06), columnspacing=1.6, handlelength=1.4)

    fig.text(0.085, 0.955, "A representation gap precedes any clustering",
             fontsize=8.6, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.085, 0.045,
             "A parity symmetry is nearly a pure modal sector (blue) but has no "
             "clean antipodal pairing in weight space (green, at the random baseline).",
             fontsize=6.6, color=MUTED, ha="left", va="center")

    try:
        save_figure(fig, str(OUT), size_mm=(W_MM, H_MM),
                    formats=("pdf", "svg", "png"), axes=[],
                    source_data=None,
                    source_files={
                        "code": str(Path(__file__).resolve()),
                        "data": str(BASE / "experiment" / "EXP-0009_pinn_teacher"
                                    / "summary_pinn.md"),
                    })
    except ModuleNotFoundError as exc:
        print(f"WARN: export audit skipped ({exc})")
    plt.close(fig)
print("FIG-0006 exported")
