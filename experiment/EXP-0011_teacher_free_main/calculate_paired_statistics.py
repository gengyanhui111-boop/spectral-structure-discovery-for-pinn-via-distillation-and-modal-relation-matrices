"""Compute paired-seed descriptive uncertainty from the EXP-0011 records.

The independent unit is the training seed. With five seeds, the percentile
bootstrap is descriptive and is not used as a significance test.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RAW_PATH = HERE / "teacher_free_main.json"
OUT_JSON = HERE / "paired_statistics.json"
OUT_MD = HERE / "paired_statistics.md"
SEED = 20261226
RESAMPLES = 10_000
CASES = ["C1", "C2", "C3", "C4", "C5"]


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values)


def direction_counts(values: list[float]) -> dict[str, int]:
    counts = Counter(
        "positive"
        if value > 0
        else "negative"
        if value < 0
        else "zero"
        for value in values
    )
    return {key: counts[key] for key in ("positive", "negative", "zero")}


def stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": sample_std(values),
        "min": min(values),
        "max": max(values),
    }


def ratio_gain(plain: np.ndarray, structured: np.ndarray) -> np.ndarray:
    return 100.0 * (1.0 - structured.mean(axis=-1) / plain.mean(axis=-1))


def summarize_case(records: list[dict]) -> dict:
    records = sorted(records, key=lambda record: record["seed"])
    plain_sym = np.asarray(
        [record["plain"]["symmetry_residual"] for record in records],
        dtype=float,
    )
    srm_sym = np.asarray(
        [record["srm"]["symmetry_residual"] for record in records],
        dtype=float,
    )
    plain_mse = np.asarray(
        [record["plain"]["heldout_mse"] for record in records],
        dtype=float,
    )
    srm_mse = np.asarray(
        [record["srm"]["heldout_mse"] for record in records],
        dtype=float,
    )
    plain_transfer = np.asarray(
        [record["plain"]["transfer_mse"] for record in records],
        dtype=float,
    )
    srm_transfer = np.asarray(
        [record["srm"]["transfer_mse"] for record in records],
        dtype=float,
    )
    per_seed_sym_gain = 100.0 * (1.0 - srm_sym / plain_sym)
    per_seed_mse_gain = 100.0 * (1.0 - srm_mse / plain_mse)
    per_seed_transfer_gain = 100.0 * (
        1.0 - srm_transfer / plain_transfer
    )

    rng = np.random.default_rng(SEED)
    indices = rng.integers(
        0, len(records), size=(RESAMPLES, len(records))
    )
    bootstrap = {}
    for name, before, after in (
        ("symmetry_gain_pct", plain_sym, srm_sym),
        ("heldout_mse_gain_pct", plain_mse, srm_mse),
        ("transfer_mse_gain_pct", plain_transfer, srm_transfer),
    ):
        values = ratio_gain(before[indices], after[indices])
        bootstrap[name] = {
            "ratio_of_means": float(
                ratio_gain(before, after)
            ),
            "bootstrap_ci95": np.quantile(
                values, [0.025, 0.975]
            ).tolist(),
            "resamples": RESAMPLES,
            "rng_seed": SEED,
        }

    return {
        "symmetry_residual_plain": stats(plain_sym.tolist()),
        "symmetry_residual_srm": stats(srm_sym.tolist()),
        "heldout_mse_plain": stats(plain_mse.tolist()),
        "heldout_mse_srm": stats(srm_mse.tolist()),
        "transfer_mse_plain": stats(plain_transfer.tolist()),
        "transfer_mse_srm": stats(srm_transfer.tolist()),
        "per_seed_gain_pct": {
            "symmetry": stats(per_seed_sym_gain.tolist()),
            "heldout_mse": stats(per_seed_mse_gain.tolist()),
            "transfer_mse": stats(per_seed_transfer_gain.tolist()),
        },
        "direction": {
            "symmetry": direction_counts(per_seed_sym_gain.tolist()),
            "heldout_mse": direction_counts(per_seed_mse_gain.tolist()),
            "transfer_mse": direction_counts(per_seed_transfer_gain.tolist()),
        },
        "bootstrap": bootstrap,
    }


def fmt_range(values: list[float], digits: int = 1) -> str:
    return f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"


def main() -> None:
    payload = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    result = {
        "experiment": "EXP-0011",
        "analysis": "paired-seed descriptive bootstrap",
        "independent_unit": "training seed",
        "seeds": [0, 1, 2, 3, 4],
        "note": "Descriptive only; no significance-test claim.",
        "cases": {
            case: summarize_case(
                [
                    record
                    for record in payload["records"]
                    if record.get("case") == case and "error" not in record
                ]
            )
            for case in CASES
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Paired-seed statistics",
        "",
        "Independent unit: training seed. Descriptive analysis only. "
        "Percentile intervals use 10,000 paired bootstrap resamples and RNG "
        f"seed {SEED}.",
        "",
        "| Case | Metric | Ratio-of-means gain | 95% interval | "
        "Per-seed mean ± SD | Positive / negative seeds |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for case in CASES:
        item = result["cases"][case]
        for metric, label in (
            ("symmetry_gain_pct", "symmetry residual reduction"),
            ("heldout_mse_gain_pct", "held-out MSE improvement"),
            ("transfer_mse_gain_pct", "transfer MSE improvement"),
        ):
            boot = item["bootstrap"][metric]
            per = item["per_seed_gain_pct"][
                "symmetry"
                if metric == "symmetry_gain_pct"
                else "heldout_mse"
                if metric == "heldout_mse_gain_pct"
                else "transfer_mse"
            ]
            direction = item["direction"][
                "symmetry"
                if metric == "symmetry_gain_pct"
                else "heldout_mse"
                if metric == "heldout_mse_gain_pct"
                else "transfer_mse"
            ]
            lines.append(
                f"| {case} | {label} | {boot['ratio_of_means']:+.1f}% | "
                f"{fmt_range(boot['bootstrap_ci95'])} | "
                f"{per['mean']:+.1f}% ± {per['sd']:.1f}% | "
                f"{direction['positive']} / {direction['negative']} |"
            )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
