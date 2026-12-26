"""Generate v8 representation-mechanism figure with separate metric panels."""

from __future__ import annotations

import shutil
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper"
if PAPER.exists():
    FIGURES = PAPER / "figures"
    SOURCE_V8 = PAPER / "source_data" / "v8"
else:
    FIGURES = ROOT / "Figure" / "Data" / "EXP-0011_v8" / "exports"
    SOURCE_V8 = ROOT / "Source_Data" / "v8"
SKILL_SCRIPTS_RAW = os.environ.get("NATURE_FIGURE_SCRIPTS")
SKILL_SCRIPTS = Path(SKILL_SCRIPTS_RAW) if SKILL_SCRIPTS_RAW else None
if SKILL_SCRIPTS is not None and SKILL_SCRIPTS.exists():
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    from figure_safety import apply_journal_suptitle_spacing
else:
    require_matplotlib_panel_alignment = None
    apply_journal_suptitle_spacing = None


CASES = ["C4", "C1", "C3", "C5", "C2"]
LABELS = ["C4\nDarcy SEM", "C1\nBurgers", "C3\nwave", "C5\nDarcy source", "C2\nPoisson"]
BLUE = "#0072B2"
GREEN = "#009E73"
INK = "#1A1A1A"
MUTED = "#69727C"


def build_data(summary: dict):
    purity = np.asarray(
        [
            summary["cases"][case]["representation"]["spectral_purity"]["mean"]
            for case in CASES
        ]
    )
    purity_sd = np.asarray(
        [
            summary["cases"][case]["representation"]["spectral_purity"]["std"]
            for case in CASES
        ]
    )
    density = np.asarray(
        [
            summary["cases"][case]["representation"][
                "weight_antipodal_density"
            ]["mean"]
            for case in CASES
        ]
    )
    density_sd = np.asarray(
        [
            summary["cases"][case]["representation"][
                "weight_antipodal_density"
            ]["std"]
            for case in CASES
        ]
    )
    return purity, purity_sd, density, density_sd


def draw(summary: dict) -> None:
    purity, purity_sd, density, density_sd = build_data(summary)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(159.2 / 25.4, 72 / 25.4),
        layout="constrained",
    )
    x = np.arange(len(CASES))
    axes[0].bar(
        x,
        purity,
        yerr=purity_sd,
        color=BLUE,
        capsize=2.5,
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
        zorder=3,
    )
    axes[0].axhline(1.0, color="#A7AFB8", lw=0.7, ls=(0, (3, 2)))
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Spectral purity")
    axes[0].set_title("a  Modal energy fraction", loc="left", pad=3)

    axes[1].bar(
        x,
        density,
        yerr=density_sd,
        color=GREEN,
        capsize=2.5,
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
        zorder=3,
    )
    axes[1].axhline(0.4, color="#A7AFB8", lw=0.7, ls=(0, (3, 2)))
    axes[1].set_ylim(0, 0.62)
    axes[1].set_ylabel("Weight antipodal density")
    axes[1].set_title("b  Weight-row pairing", loc="left", pad=3)

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(LABELS)
        axis.set_xlim(-0.6, len(CASES) - 0.4)
        axis.grid(axis="y", color="#ECEFF2", linewidth=0.5, zorder=0)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", length=2.5, colors=MUTED)
        axis.yaxis.label.set_color(INK)
        axis.xaxis.label.set_color(INK)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color("#A7AFB8")

    if apply_journal_suptitle_spacing is not None:
        apply_journal_suptitle_spacing(fig)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=FIGURES / "v8_fig6_motivation.alignment.json",
            overlay_svg=FIGURES / "v8_fig6_motivation.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=False,
            strict=True,
        )
    else:
        print("Alignment audit skipped: nature-figure scripts not installed")
    fig.savefig(FIGURES / "v8_fig6_motivation.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "v8_fig6_motivation.svg", bbox_inches="tight")
    fig.savefig(
        FIGURES / "v8_fig6_motivation.png",
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        FIGURES / "v8_fig6_motivation.tiff",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    summary = __import__("json").loads(
        (HERE / "summary_teacher_free.json").read_text(encoding="utf-8")
    )
    SOURCE_V8.mkdir(parents=True, exist_ok=True)
    v7_source = PAPER / "source_data" / "v7"
    if v7_source.exists():
        for source in v7_source.iterdir():
            shutil.copy2(source, SOURCE_V8 / source.name)
    shutil.copy2(HERE / "v8_statistics.json", SOURCE_V8 / "paired_statistics.json")
    shutil.copy2(HERE / "v8_statistics.md", SOURCE_V8 / "paired_statistics.md")
    draw(summary)
    print("V8_FIGURES_OK")


if __name__ == "__main__":
    main()
