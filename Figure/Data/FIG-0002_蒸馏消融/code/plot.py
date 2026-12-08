"""FIG-0002: fair distillation ablation. Run with the light-chart Python env."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[2]
sys.path.insert(0, "/Users/gyh/.workbuddy/skills/light-chart/scripts")
from editorial import figure_style
from publication import save_figure
from project_style import role

STYLE = BASE / "Figure" / "project-style.json"
CSV = HERE / "data" / "fig2_data.csv"
OUT = HERE / "exports" / "fig2_distillation_ablation"

df = pd.read_csv(CSV)
cases = [g.sort_values("seed") for _, g in df.groupby("case", sort=False)]
labels = [g["case_label"].iloc[0].replace(" ", "\n", 1) for g in cases]

with figure_style(project=str(STYLE), lang="en"):
    fig = plt.figure(figsize=(180 / 25.4, 82 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.42,
                          left=0.105, right=0.985, bottom=0.21, top=0.84)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # (A) direct vs distilled symmetry residual
    for i, g in enumerate(cases):
        d = g["direct_sym"].to_numpy(dtype=float)
        t = g["distilled_sym"].to_numpy(dtype=float)
        for a, b in zip(d, t):
            ax1.plot([i - 0.09, i + 0.09], [a, b], color=role("muted"),
                     linewidth=0.5, zorder=1)
        ax1.scatter(np.full(len(g), i - 0.09), d, s=17, marker="o",
                    facecolors="none", edgecolors=role("baseline"), linewidths=0.9,
                    label="Direct" if i == 0 else "_nolegend_", zorder=3)
        ax1.scatter(np.full(len(g), i + 0.09), t, s=20, marker="s",
                    color=role("primary"),
                    label="Distilled" if i == 0 else "_nolegend_", zorder=3)
        ax1.hlines(np.mean(d), i - 0.16, i - 0.02, color=role("baseline"),
                   linewidth=1.1, zorder=4)
        ax1.hlines(np.mean(t), i + 0.02, i + 0.16, color=role("primary"),
                   linewidth=1.1, zorder=4)
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 1.2)
    ax1.set_yticks([0.02, 0.05, 0.1, 0.3, 1.0])
    ax1.set_ylabel("Symmetry residual (log scale)")
    ax1.set_title("Direct vs distilled student", loc="left", fontsize=8)
    ax1.legend(loc="upper left", fontsize=7, frameon=False)

    # (B) paired distillation gain, including negative values
    for i, g in enumerate(cases):
        y = g["distill_gain_pct"].to_numpy(dtype=float)
        x = i + np.linspace(-0.10, 0.10, len(y))
        ax2.scatter(x, y, s=17, color=role("primary"), alpha=0.85,
                    edgecolors="white", linewidths=0.4, zorder=3)
        m = float(np.mean(y))
        ax2.hlines(m, i - 0.20, i + 0.20, color=role("ink"),
                   linewidth=1.1, zorder=4)
    ax2.axhline(0, color=role("muted"), linewidth=0.7, linestyle="--", zorder=2)
    ax2.set_ylim(-310, 55)
    ax2.set_yticks([-300, -200, -100, 0, 25, 50])
    ax2.set_ylabel("Distillation gain (%)")
    ax2.set_title("Gain is case-dependent", loc="left", fontsize=8)

    for ax, lab in ((ax1, "A"), (ax2, "B")):
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.text(-0.16, 1.10, lab, transform=ax.transAxes,
                fontsize=9, fontweight="bold", color=role("ink"))
        ax.grid(axis="y", color=role("missing"), linewidth=0.35, zorder=0)

    save_figure(
        fig,
        str(OUT),
        size_mm=(180, 82),
        formats=("pdf", "svg", "png"),
        axes=[],
        source_data=str(CSV),
        source_files={
            "code": str(Path(__file__).relative_to(BASE)),
            "task": str((HERE / "task.json").relative_to(BASE)),
            "caption": str((HERE / "caption.md").relative_to(BASE)),
        },
    )
    plt.close(fig)
print("FIG-0002 exported")
