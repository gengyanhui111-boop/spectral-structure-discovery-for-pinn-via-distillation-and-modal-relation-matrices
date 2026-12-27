"""Aggregate EXP-0012 factor controls."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
records = json.loads((HERE / "factor_controls.json").read_text(encoding="utf-8"))
cases = ["C1", "C2", "C3", "C4", "C5"]
branches = [
    "plain",
    "oracle_hard",
    "spectral_average_hard",
    "spectral_ward_hard",
    "weight_average_tie",
    "weight_average_tie_hard",
    "weight_ward_tie",
    "weight_ward_tie_hard",
]


def sd(values):
    return statistics.stdev(values)


def gain(before, after, metric):
    a = np.asarray([row["branches"][before][metric] for row in rows])
    b = np.asarray([row["branches"][after][metric] for row in rows])
    values = 100 * (1 - b / a)
    return {
        "ratio_of_means": float(100 * (1 - b.mean() / a.mean())),
        "per_seed_mean": float(values.mean()),
        "per_seed_sd": float(sd(values.tolist())),
        "positive": int(np.sum(values > 0)),
        "negative": int(np.sum(values < 0)),
    }


result = {"experiment": "EXP-0012", "cases": {}}
for case in cases:
    rows = sorted(
        [record for record in records if record["case"] == case],
        key=lambda record: record["seed"],
    )
    case_result = {"n": len(rows), "branches": {}, "paired_effects": {}}
    for branch in branches:
        case_result["branches"][branch] = {}
        for metric in ("symmetry_residual", "heldout_mse", "transfer_mse", "params"):
            values = [row["branches"][branch][metric] for row in rows]
            case_result["branches"][branch][metric] = {
                "mean": statistics.fmean(values),
                "sd": sd(values),
            }
    case_result["paired_effects"] = {
        "average_tie_add_hard_symmetry": gain(
            "weight_average_tie",
            "weight_average_tie_hard",
            "symmetry_residual",
        ),
        "average_tie_add_hard_mse": gain(
            "weight_average_tie",
            "weight_average_tie_hard",
            "heldout_mse",
        ),
        "ward_tie_add_hard_symmetry": gain(
            "weight_ward_tie",
            "weight_ward_tie_hard",
            "symmetry_residual",
        ),
        "ward_tie_add_hard_mse": gain(
            "weight_ward_tie",
            "weight_ward_tie_hard",
            "heldout_mse",
        ),
        "average_to_ward_no_hard_symmetry": gain(
            "weight_average_tie",
            "weight_ward_tie",
            "symmetry_residual",
        ),
        "average_to_ward_no_hard_mse": gain(
            "weight_average_tie",
            "weight_ward_tie",
            "heldout_mse",
        ),
    }
    case_result["max_parameter_differences"] = {
        key: max(row["equality"][key] for row in rows)
        for key in (
            "oracle_vs_spectral_average_max_param_diff",
            "oracle_vs_spectral_ward_max_param_diff",
            "spectral_average_vs_ward_max_param_diff",
        )
    }
    case_result["support_ari_average_vs_ward_mean"] = (
        statistics.fmean(
            row["equality"]["spectral_support_ari_average_vs_ward"]
            for row in rows
            if row["equality"]["spectral_support_ari_average_vs_ward"] is not None
        )
        if any(
            row["equality"]["spectral_support_ari_average_vs_ward"] is not None
            for row in rows
        )
        else None
    )
    result["cases"][case] = case_result

(HERE / "summary_factor_controls.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8"
)

lines = [
    "# EXP-0012 factor-control results",
    "",
    "Independent unit: training seed. No teacher or distillation.",
    "",
    "| Case | Oracle vs spectral average max diff | Oracle vs spectral Ward max diff | Average vs Ward support ARI |",
    "|---|---:|---:|---:|",
]
for case in cases:
    item = result["cases"][case]
    diffs = item["max_parameter_differences"]
    ari = item["support_ari_average_vs_ward_mean"]
    lines.append(
        f"| {case} | {diffs['oracle_vs_spectral_average_max_param_diff']:.3g} | "
        f"{diffs['oracle_vs_spectral_ward_max_param_diff']:.3g} | "
        f"{'n/a' if ari is None else f'{ari:.3f}'} |"
    )
lines.extend(
    [
        "",
        "| Case | Comparison | symmetry gain | MSE gain |",
        "|---|---|---:|---:|",
    ]
)
for case in cases:
    effect = result["cases"][case]["paired_effects"]
    for label, sym_key, mse_key in (
        (
            "weight average tie to tie + hard",
            "average_tie_add_hard_symmetry",
            "average_tie_add_hard_mse",
        ),
        (
            "weight Ward tie to tie + hard",
            "ward_tie_add_hard_symmetry",
            "ward_tie_add_hard_mse",
        ),
        (
            "average to Ward linkage, no hard",
            "average_to_ward_no_hard_symmetry",
            "average_to_ward_no_hard_mse",
        ),
    ):
        lines.append(
            f"| {case} | {label} | "
            f"{effect[sym_key]['ratio_of_means']:+.1f}% | "
            f"{effect[mse_key]['ratio_of_means']:+.1f}% |"
        )
(HERE / "summary_factor_controls.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)
print(HERE / "summary_factor_controls.md")
