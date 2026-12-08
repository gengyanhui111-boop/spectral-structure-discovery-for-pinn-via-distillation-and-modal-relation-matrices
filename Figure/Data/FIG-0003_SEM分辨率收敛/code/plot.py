"""FIG-0003: SEM resolution convergence. Run with the light-chart Python env."""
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
CSV = HERE / "data" / "fig3_data.csv"
OUT = HERE / "exports" / "fig3_sem_resolution"

df = pd.read_csv(CSV)
Ns = sorted(df["N"].unique())
solver = df.drop_duplicates("N").sort_values("N")
groups = [g.sort_values("seed") for _, g in df.groupby("N", sort=False)]

with figure_style(project=str(STYLE), lang="en"):
    fig = plt.figure(figsize=(180 / 25.4, 76 / 25.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.50,
                          left=0.105, right=0.985, bottom=0.21, top=0.84)
    a1, a2, a3 = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # (A) solver p-convergence
    a1.plot(solver["N"], solver["p_L2"], marker="o", color=role("primary"),
            linewidth=1.0, markersize=3.5, label="Pressure L2", zorder=3)
    a1.plot(solver["N"], solver["u_L2"], marker="^", color=role("accent"),
            linewidth=1.0, linestyle="--", markersize=3.5,
            label="Velocity L2", zorder=3)
    a1.set_yscale("log")
    a1.set_ylim(5e-10, 1e-2)
    a1.set_yticks([1e-9, 1e-7, 1e-5, 1e-3])
    a1.set_ylabel("Discrete $L_2$ error")
    a1.set_title("SEM reference converges", loc="left", fontsize=8)
    a1.legend(loc="lower left", fontsize=6.8, frameon=False)

    # helper for mean lines + seed points
    def paired(ax, col_plain, col_struct, log=False):
        mp, ms = [], []
        for i, g in enumerate(groups):
            p = g[col_plain].to_numpy(dtype=float)
            s = g[col_struct].to_numpy(dtype=float)
            mp.append(float(np.mean(p)))
            ms.append(float(np.mean(s)))
            ax.scatter(np.full(len(p), i - 0.07), p, s=11, marker="o",
                       facecolors="none", edgecolors=role("baseline"),
                       linewidths=0.7, zorder=3)
            ax.scatter(np.full(len(s), i + 0.07), s, s=13, marker="s",
                       color=role("primary"), zorder=3)
        ax.plot(np.arange(len(groups)) - 0.07, mp, color=role("baseline"),
                linewidth=1.0, linestyle="--", marker="_", markersize=5,
                label="Plain", zorder=4)
        ax.plot(np.arange(len(groups)) + 0.07, ms, color=role("primary"),
                linewidth=1.0, marker="_", markersize=5,
                label="Structured", zorder=4)

    # (B) rotational residual
    paired(a2, "sym_plain", "sym_struct")
    a2.set_ylim(-0.01, 0.25)
    a2.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    a2.set_ylabel("Rotational residual")
    a2.set_title("Constraint holds at every N", loc="left", fontsize=8)

    # (C) held-out MSE
    paired(a3, "mse_plain", "mse_struct", log=True)
    a3.set_yscale("log")
    a3.set_ylim(5e-5, 2e-2)
    a3.set_yticks([1e-4, 1e-3, 1e-2])
    a3.set_ylabel("Held-out MSE")
    a3.set_title("Accuracy improves at every N", loc="left", fontsize=8)

    for ax in (a1, a2, a3):
        ax.set_xticks(np.arange(len(Ns)))
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_xlabel("Polynomial degree $N$")
        ax.grid(axis="y", color=role("missing"), linewidth=0.35, zorder=0)
    for ax, lab in ((a1, "A"), (a2, "B"), (a3, "C")):
        ax.text(-0.17, 1.10, lab, transform=ax.transAxes,
                fontsize=9, fontweight="bold", color=role("ink"))
    a2.legend(loc="upper right", fontsize=6.8, frameon=False)

    save_figure(
        fig,
        str(OUT),
        size_mm=(180, 76),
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
print("FIG-0003 exported")
