"""Aggregate EXP-0013 stress-suite results."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
records = json.loads((HERE / "stress_suite.json").read_text(encoding="utf-8"))
cases = ["S1_burgers_low_viscosity", "S2_poisson_m5", "S3_darcy_sem_N11"]


def bootstrap(before, after, seed=20261226, resamples=10000):
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    values = 100 * (1 - after / before)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(resamples, len(values)))
    samples = 100 * (
        1 - after[idx].mean(axis=1) / before[idx].mean(axis=1)
    )
    return {
        "ratio_of_means": float(100 * (1 - after.mean() / before.mean())),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "per_seed_mean": float(values.mean()),
        "per_seed_sd": float(statistics.stdev(values.tolist())),
        "positive": int(np.sum(values > 0)),
        "negative": int(np.sum(values < 0)),
    }


result = {"experiment": "EXP-0013", "cases": {}}
lines = [
    "# EXP-0013 stress-suite results",
    "",
    "Independent unit: training seed (n=5). Intervals are descriptive 95% "
    "paired percentile-bootstrap intervals with 10,000 resamples and RNG seed "
    "20261226.",
    "",
    "| Case | symmetry plain to hard | symmetry gain [95% CI] | "
    "MSE plain to hard | MSE gain [95% CI] | positive MSE seeds |",
    "|---|---:|---:|---:|---:|---:|",
]
for case in cases:
    rows = sorted(
        [record for record in records if record["case"] == case],
        key=lambda record: record["seed"],
    )
    plain_sym = [row["branches"]["plain"]["symmetry_residual"] for row in rows]
    hard_sym = [row["branches"]["hard"]["symmetry_residual"] for row in rows]
    plain_mse = [row["branches"]["plain"]["heldout_mse"] for row in rows]
    hard_mse = [row["branches"]["hard"]["heldout_mse"] for row in rows]
    sym_effect = bootstrap(plain_sym, hard_sym)
    mse_effect = bootstrap(plain_mse, hard_mse)
    result["cases"][case] = {
        "n": len(rows),
        "symmetry_residual_plain_mean": np.mean(plain_sym),
        "symmetry_residual_hard_mean": np.mean(hard_sym),
        "heldout_mse_plain_mean": np.mean(plain_mse),
        "heldout_mse_hard_mean": np.mean(hard_mse),
        "symmetry_effect": sym_effect,
        "heldout_mse_effect": mse_effect,
        "weight_average_tie_symmetry_mean": statistics.fmean(
            row["branches"]["weight_average_tie"]["symmetry_residual"]
            for row in rows
        ),
        "weight_ward_tie_symmetry_mean": statistics.fmean(
            row["branches"]["weight_ward_tie"]["symmetry_residual"]
            for row in rows
        ),
    }
    lines.append(
        f"| {case} | {np.mean(plain_sym):.5g} to {np.mean(hard_sym):.5g} | "
        f"+{sym_effect['ratio_of_means']:.1f}% "
        f"[{sym_effect['ci95'][0]:.1f}, {sym_effect['ci95'][1]:.1f}] | "
        f"{np.mean(plain_mse):.6g} to {np.mean(hard_mse):.6g} | "
        f"{mse_effect['ratio_of_means']:+.1f}% "
        f"[{mse_effect['ci95'][0]:.1f}, {mse_effect['ci95'][1]:.1f}] | "
        f"{mse_effect['positive']}/5 |"
    )
(HERE / "summary_stress_suite.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8"
)
(HERE / "summary_stress_suite.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)
print(HERE / "summary_stress_suite.md")
