"""Generate v7 source data and non-field-map figures from EXP-0011."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
OBJECT_ROOT = HERE.parents[1]
PAPER = OBJECT_ROOT / "paper"
FIGURES = PAPER / "figures"
SOURCE_DATA = PAPER / "source_data" / "v7"
RAW_PATH = HERE / "teacher_free_main.json"
SUMMARY_PATH = HERE / "summary_teacher_free.json"
MESH_PATH = OBJECT_ROOT / "experiment" / "EXP-0009_pinn_teacher" / "mesh_convergence_pinn.json"

CASES = ["C1", "C2", "C3", "C4", "C5"]
LABELS = {
    "C1": "C1 Burgers",
    "C2": "C2 Poisson",
    "C3": "C3 wave",
    "C4": "C4 Darcy SEM",
    "C5": "C5 Darcy source",
}
BLUE = "#0072B2"
GREEN = "#009E73"
INK = "#1A1A1A"
MUTED = "#69727C"
GRID = "#D9DEE4"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def source_tables(payload: dict, summary: dict) -> None:
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    main_rows = []
    per_seed_rows = []
    wrm_rows = []
    for record in payload["records"]:
        if "error" in record:
            continue
        plain_sym = record["plain"]["symmetry_residual"]
        srm_sym = record["srm"]["symmetry_residual"]
        plain_mse = record["plain"]["heldout_mse"]
        srm_mse = record["srm"]["heldout_mse"]
        main_rows.append(
            {
                "case": record["case"],
                "seed": record["seed"],
                "sym_plain": plain_sym,
                "sym_srm": srm_sym,
                "sym_reduction_pct": 100.0
                * (1.0 - srm_sym / plain_sym)
                if plain_sym
                else "",
                "mse_plain": plain_mse,
                "mse_srm": srm_mse,
                "mse_gain_pct": 100.0
                * (1.0 - srm_mse / plain_mse),
                "transfer_plain": record["plain"]["transfer_mse"],
                "transfer_srm": record["srm"]["transfer_mse"],
            }
        )
        per_seed_rows.append(main_rows[-1])
        for item in record["wrm"]:
            wrm_rows.append(
                {
                    "case": record["case"],
                    "seed": record["seed"],
                    "mode": item["mode"],
                    "cluster_count": item["cluster_count"],
                    "tie_reduction": item["tie_reduction"],
                    "sym_residual": item["symmetry_residual"],
                    "heldout_mse": item["heldout_mse"],
                    "transfer_mse": item["transfer_mse"],
                    "student_params": item["student_params"],
                }
            )
    write_csv(
        SOURCE_DATA / "main_results_per_seed.csv",
        list(main_rows[0]),
        main_rows,
    )

    aggregate_rows = []
    transfer_rows = []
    param_rows = []
    mechanism_rows = []
    for case in CASES:
        item = summary["cases"][case]
        aggregate_rows.append(
            {
                "case": case,
                "sym_plain_mean": item["plain_symmetry_residual"]["mean"],
                "sym_plain_std": item["plain_symmetry_residual"]["std"],
                "sym_srm_mean": item["srm_symmetry_residual"]["mean"],
                "sym_srm_std": item["srm_symmetry_residual"]["std"],
                "mse_plain_mean": item["plain_heldout_mse"]["mean"],
                "mse_plain_std": item["plain_heldout_mse"]["std"],
                "mse_srm_mean": item["srm_heldout_mse"]["mean"],
                "mse_srm_std": item["srm_heldout_mse"]["std"],
                "mse_gain_ratio_of_means_pct": item[
                    "heldout_mse_gain_ratio_of_means_pct"
                ],
                "mse_positive_seeds": item["heldout_mse_direction"]["positive"],
                "mse_negative_seeds": item["heldout_mse_direction"]["negative"],
            }
        )
        transfer_rows.append(
            {
                "case": case,
                "plain_transfer_mean": item["plain_transfer_mse"]["mean"],
                "plain_transfer_std": item["plain_transfer_mse"]["std"],
                "srm_transfer_mean": item["srm_transfer_mse"]["mean"],
                "srm_transfer_std": item["srm_transfer_mse"]["std"],
                "transfer_gain_ratio_of_means_pct": item[
                    "transfer_mse_gain_ratio_of_means_pct"
                ],
            }
        )
        param_rows.append(
            {
                "case": case,
                "front_end_params": item["params"]["front_end"]["mean"],
                "plain_params": item["params"]["plain"]["mean"],
                "srm_params": item["params"]["srm"]["mean"],
                "wrm_k4_params": item["wrm"]["K4"]["student_params"]["mean"],
            }
        )
        mechanism_rows.append(
            {
                "case": case,
                "spectral_purity": item["representation"]["spectral_purity"][
                    "mean"
                ],
                "weight_antipodal_density": item["representation"][
                    "weight_antipodal_density"
                ]["mean"],
                "support_ari": (
                    item["representation"]["support_ari"]["mean"]
                    if item["representation"]["support_ari"]
                    else ""
                ),
            }
        )
    write_csv(
        SOURCE_DATA / "main_results_summary.csv",
        list(aggregate_rows[0]),
        aggregate_rows,
    )
    write_csv(
        SOURCE_DATA / "transfer_results.csv",
        list(transfer_rows[0]),
        transfer_rows,
    )
    write_csv(
        SOURCE_DATA / "parameter_counts.csv",
        list(param_rows[0]),
        param_rows,
    )
    write_csv(
        SOURCE_DATA / "representation_metrics.csv",
        list(mechanism_rows[0]),
        mechanism_rows,
    )
    write_csv(
        SOURCE_DATA / "wrm_results_per_seed.csv",
        list(wrm_rows[0]),
        wrm_rows,
    )


def motivation_figure(summary: dict) -> None:
    order = ["C1", "C3", "C5", "C2"]
    labels = ["C1\nBurgers", "C3\nwave", "C5\nDarcy", "C2\nPoisson"]
    purity = np.array(
        [
            summary["cases"][case]["representation"]["spectral_purity"]["mean"]
            for case in order
        ]
    )
    density = np.array(
        [
            summary["cases"][case]["representation"][
                "weight_antipodal_density"
            ]["mean"]
            for case in order
        ]
    )
    fig, ax = plt.subplots(figsize=(159.2 / 25.4, 78 / 25.4))
    x = np.arange(len(order))
    width = 0.34
    bars1 = ax.bar(
        x - width / 2,
        purity,
        width,
        color=BLUE,
        label="spectral purity",
        zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2,
        density,
        width,
        color=GREEN,
        label="weight antipodal density",
        zorder=3,
    )
    ax.axhline(1.0, color=GRID, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.axhline(0.4, color=GRID, linewidth=0.8, linestyle=(0, (3, 2)))
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.015,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=INK,
            )
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("energy fraction / mean |cos|")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", color="#ECEFF2", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "v7_fig6_motivation.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "v7_fig6_motivation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def per_seed_figure(payload: dict) -> None:
    records_by_case = {
        case: sorted(
            [
                record
                for record in payload["records"]
                if record.get("case") == case and "error" not in record
            ],
            key=lambda record: record["seed"],
        )
        for case in CASES
    }
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 82 / 25.4))
    for index, case in enumerate(CASES):
        records = records_by_case[case]
        reductions = [
            100.0
            * (
                1.0
                - record["srm"]["symmetry_residual"]
                / record["plain"]["symmetry_residual"]
            )
            for record in records
        ]
        xpos = index + np.linspace(-0.12, 0.12, len(records))
        axes[0].scatter(xpos, reductions, s=18, color=BLUE, zorder=3)
        axes[0].hlines(np.mean(reductions), index - 0.2, index + 0.2, color=INK)

        plain = [record["plain"]["heldout_mse"] for record in records]
        structured = [record["srm"]["heldout_mse"] for record in records]
        for before, after in zip(plain, structured):
            axes[1].plot(
                [index - 0.1, index + 0.1],
                [before, after],
                color=GRID,
                linewidth=0.7,
            )
        axes[1].scatter(
            np.full(len(plain), index - 0.1),
            plain,
            s=17,
            facecolors="none",
            edgecolors=MUTED,
            linewidths=0.8,
        )
        axes[1].scatter(
            np.full(len(structured), index + 0.1),
            structured,
            s=18,
            color=BLUE,
        )
    axes[0].set_ylim(-2, 106)
    axes[0].set_ylabel("Symmetry residual reduction (%)")
    axes[0].set_title("A  Structure", loc="left", fontsize=8, fontweight="bold")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Held-out MSE")
    axes[1].set_title("B  Accuracy", loc="left", fontsize=8, fontweight="bold")
    for axis in axes:
        axis.set_xticks(np.arange(len(CASES)))
        axis.set_xticklabels([LABELS[case].replace(" ", "\n", 1) for case in CASES])
        axis.grid(axis="y", color="#ECEFF2", linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "v7_fig1_structure_effect.pdf", bbox_inches="tight")
    fig.savefig(
        FIGURES / "v7_fig1_structure_effect.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def solver_figure() -> None:
    mesh = json.loads(MESH_PATH.read_text(encoding="utf-8"))
    records = mesh["discretization"]
    degrees = [int(record["N"]) for record in records]
    pressure = [float(record["p_L2"]) for record in records]
    velocity = [float(record["u_L2"]) for record in records]
    rotation = [float(record["discrete_rot2_residual"]) for record in records]
    write_csv(
        SOURCE_DATA / "solver_convergence.csv",
        [
            "N",
            "pressure_dof",
            "p_L2",
            "u_L2",
            "discrete_rot2_residual",
        ],
        [
            {
                "N": record["N"],
                "pressure_dof": record["pressure_dof"],
                "p_L2": record["p_L2"],
                "u_L2": record["u_L2"],
                "discrete_rot2_residual": record["discrete_rot2_residual"],
            }
            for record in records
        ],
    )
    fig, axes = plt.subplots(1, 2, figsize=(159.2 / 25.4, 72 / 25.4))
    axes[0].semilogy(degrees, pressure, "o-", color=BLUE, label="pressure")
    axes[0].semilogy(degrees, velocity, "s--", color=GREEN, label="velocity")
    axes[0].set_xlabel("Polynomial degree N")
    axes[0].set_ylabel("$L_2$ error")
    axes[0].set_xticks(degrees)
    axes[0].legend(frameon=False)
    axes[0].set_title("A  Reference-solution convergence", loc="left", fontweight="bold")
    axes[1].semilogy(degrees, rotation, "o-", color=INK)
    axes[1].set_xlabel("Polynomial degree N")
    axes[1].set_ylabel("Discrete rotational residual")
    axes[1].set_xticks(degrees)
    axes[1].set_title("B  Rotational integrity", loc="left", fontweight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#ECEFF2", linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "v7_fig3_solver_convergence.pdf", bbox_inches="tight")
    fig.savefig(
        FIGURES / "v7_fig3_solver_convergence.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def copy_method_figure() -> None:
    for suffix in ("pdf", "png"):
        source = FIGURES / f"fig0_method.{suffix}"
        target = FIGURES / f"v7_fig0_method.{suffix}"
        shutil.copy2(source, target)


def main() -> None:
    configure_matplotlib()
    payload = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if not summary["qc"]["passed"]:
        raise RuntimeError("EXP-0011 QC must pass before figure generation")
    source_tables(payload, summary)
    motivation_figure(summary)
    per_seed_figure(payload)
    solver_figure()
    copy_method_figure()
    print(f"V7_ARTIFACTS_OK -> {FIGURES}")


if __name__ == "__main__":
    main()
