"""Aggregate and QC the EXP-0011 teacher-free main results."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = HERE / "teacher_free_main.json"
SUMMARY_JSON = HERE / "summary_teacher_free.json"
SUMMARY_MD = HERE / "summary_teacher_free.md"

CASES = ["C1", "C2", "C3", "C4", "C5"]
EXPECTED_SEEDS = {0, 1, 2, 3, 4}
EXPECTED_MODES = ["OFFICIAL", "K2", "K4", "K8"]


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summary(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": sample_sd(values),
        "min": min(values),
        "max": max(values),
    }


def gain(before: float, after: float) -> float | None:
    if before == 0:
        return None
    return 100.0 * (1.0 - after / before)


def round_gain(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def fmt(value: float | None, digits: int = 5) -> str:
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    if abs(value) < 10 ** (-digits):
        return f"{value:.3e}"
    return f"{value:.{digits}f}"


def direction_counts(values: list[float]) -> dict[str, int]:
    counts = Counter("zero" for _ in [])
    counts = Counter()
    for value in values:
        if value > 0:
            counts["positive"] += 1
        elif value < 0:
            counts["negative"] += 1
        else:
            counts["zero"] += 1
    return {key: counts[key] for key in ("positive", "negative", "zero")}


def aggregate_case(records: list[dict]) -> dict:
    plain_sym = [record["plain"]["symmetry_residual"] for record in records]
    srm_sym = [record["srm"]["symmetry_residual"] for record in records]
    plain_mse = [record["plain"]["heldout_mse"] for record in records]
    srm_mse = [record["srm"]["heldout_mse"] for record in records]
    plain_transfer = [record["plain"]["transfer_mse"] for record in records]
    srm_transfer = [record["srm"]["transfer_mse"] for record in records]

    per_seed_sym_gain = [
        gain(plain, structured)
        for plain, structured in zip(plain_sym, srm_sym)
    ]
    per_seed_mse_gain = [
        gain(plain, structured)
        for plain, structured in zip(plain_mse, srm_mse)
    ]
    per_seed_transfer_gain = [
        gain(plain, structured)
        for plain, structured in zip(plain_transfer, srm_transfer)
    ]
    finite_sym_gain = [
        value for value in per_seed_sym_gain if value is not None
    ]
    finite_mse_gain = [
        value for value in per_seed_mse_gain if value is not None
    ]
    finite_transfer_gain = [
        value for value in per_seed_transfer_gain if value is not None
    ]

    plain_sym_mean = statistics.fmean(plain_sym)
    srm_sym_mean = statistics.fmean(srm_sym)
    plain_mse_mean = statistics.fmean(plain_mse)
    srm_mse_mean = statistics.fmean(srm_mse)
    plain_transfer_mean = statistics.fmean(plain_transfer)
    srm_transfer_mean = statistics.fmean(srm_transfer)

    wrm = {}
    for mode in EXPECTED_MODES:
        mode_records = [
            next(item for item in record["wrm"] if item["mode"] == mode)
            for record in records
        ]
        wrm[mode] = {
            "symmetry_residual": summary(
                [item["symmetry_residual"] for item in mode_records]
            ),
            "heldout_mse": summary(
                [item["heldout_mse"] for item in mode_records]
            ),
            "transfer_mse": summary(
                [item["transfer_mse"] for item in mode_records]
            ),
            "student_params": summary(
                [float(item["student_params"]) for item in mode_records]
            ),
            "cluster_count": summary(
                [float(item["cluster_count"]) for item in mode_records]
            ),
            "tie_reduction": summary(
                [float(item["tie_reduction"]) for item in mode_records]
            ),
        }

    spectral_purity = [
        record["front_end"]["spectral_purity"] for record in records
    ]
    weight_density = [
        record["front_end"]["weight_antipodal_density"]
        for record in records
    ]
    support_ari = [
        record["front_end"]["support_ari"]
        for record in records
        if record["front_end"]["support_ari"] is not None
    ]

    return {
        "plain_symmetry_residual": summary(plain_sym),
        "srm_symmetry_residual": summary(srm_sym),
        "symmetry_gain_ratio_of_means_pct": round_gain(
            gain(plain_sym_mean, srm_sym_mean)
        ),
        "symmetry_gain_per_seed_pct": summary(finite_sym_gain),
        "symmetry_direction": direction_counts(finite_sym_gain),
        "plain_heldout_mse": summary(plain_mse),
        "srm_heldout_mse": summary(srm_mse),
        "heldout_mse_gain_ratio_of_means_pct": round_gain(
            gain(plain_mse_mean, srm_mse_mean)
        ),
        "heldout_mse_gain_per_seed_pct": summary(finite_mse_gain),
        "heldout_mse_direction": direction_counts(finite_mse_gain),
        "plain_transfer_mse": summary(plain_transfer),
        "srm_transfer_mse": summary(srm_transfer),
        "transfer_mse_gain_ratio_of_means_pct": round_gain(
            gain(plain_transfer_mean, srm_transfer_mean)
        ),
        "transfer_mse_gain_per_seed_pct": summary(finite_transfer_gain),
        "transfer_mse_direction": direction_counts(finite_transfer_gain),
        "wrm": wrm,
        "representation": {
            "spectral_purity": summary(spectral_purity),
            "weight_antipodal_density": summary(weight_density),
            "support_ari": summary(support_ari) if support_ari else None,
        },
        "params": {
            "front_end": summary(
                [float(record["front_end"]["params"]) for record in records]
            ),
            "plain": summary(
                [float(record["plain"]["params"]) for record in records]
            ),
            "srm": summary(
                [float(record["srm"]["params"]) for record in records]
            ),
        },
    }


def qc(payload: dict) -> dict:
    records = payload.get("records", [])
    tests = {}

    expected_pairs = {
        (case, seed) for case in CASES for seed in EXPECTED_SEEDS
    }
    actual_pairs = {
        (record.get("case"), record.get("seed"))
        for record in records
        if "error" not in record
    }
    errors = [record for record in records if "error" in record]
    tests["expected_25_successful_records"] = len(actual_pairs) == 25
    tests["no_errors"] = not errors
    tests["exact_case_seed_set"] = actual_pairs == expected_pairs
    tests["no_teacher_mode"] = all(
        record.get("teacher_mode") is None for record in records
        if "error" not in record
    )
    tests["no_distillation"] = all(
        record.get("distillation") is False for record in records
        if "error" not in record
    )
    tests["all_four_wrm_modes"] = all(
        [item["mode"] for item in record["wrm"]] == EXPECTED_MODES
        for record in records
        if "error" not in record
    )
    tests["hard_srm_residual_below_1e-4"] = all(
        record["srm"]["symmetry_residual"] < 1e-4
        for record in records
        if "error" not in record
    )

    numeric_values = []
    for record in records:
        if "error" in record:
            continue
        numeric_values.extend(
            [
                record["front_end"]["heldout_mse"],
                record["front_end"]["symmetry_residual"],
                record["front_end"]["spectral_purity"],
                record["front_end"]["weight_antipodal_density"],
                record["plain"]["symmetry_residual"],
                record["plain"]["heldout_mse"],
                record["plain"]["transfer_mse"],
                record["srm"]["symmetry_residual"],
                record["srm"]["heldout_mse"],
                record["srm"]["transfer_mse"],
            ]
        )
        for item in record["wrm"]:
            numeric_values.extend(
                [
                    item["symmetry_residual"],
                    item["heldout_mse"],
                    item["transfer_mse"],
                ]
            )
    tests["all_required_metrics_finite"] = all(
        math.isfinite(value) for value in numeric_values
    )

    return {
        "passed": all(tests.values()),
        "tests": tests,
        "errors": errors,
    }


def write_markdown(payload: dict, result: dict, qc_result: dict) -> None:
    lines = [
        "# EXP-0011 teacher-free summary",
        "",
        f"- Records: {len(payload['records'])}",
        f"- QC: {'PASS' if qc_result['passed'] else 'FAIL'}",
        "- Teacher: none",
        "- Distillation: false",
        "- Symmetry residual: closed 513-point grid including endpoints",
        "- Main comparison: width-20 direct front end, plain width-20 "
        "student and hard-constrained width-20 student",
        "- W-RM: same direct front end, no hard symmetry; four clustering modes",
        "- The old teacher/student compression ratio is not reported.",
        "",
        "## Main results",
        "",
        "Gains are ratio-of-means unless otherwise noted. Direction counts use "
        "per-seed gains.",
        "",
        "| Case | sym-res plain → S-RM | sym gain | MSE plain → S-RM | MSE gain | "
        "MSE direction +/−/0 | transfer gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in CASES:
        item = result["cases"][case]
        direction = item["heldout_mse_direction"]
        lines.append(
            f"| {case} | "
            f"{fmt(item['plain_symmetry_residual']['mean'])} → "
            f"{fmt(item['srm_symmetry_residual']['mean'])} | "
            f"{fmt(item['symmetry_gain_ratio_of_means_pct'], 3)}% | "
            f"{fmt(item['plain_heldout_mse']['mean'])} → "
            f"{fmt(item['srm_heldout_mse']['mean'])} | "
            f"{fmt(item['heldout_mse_gain_ratio_of_means_pct'], 3)}% | "
            f"{direction['positive']}/{direction['negative']}/"
            f"{direction['zero']} | "
            f"{fmt(item['transfer_mse_gain_ratio_of_means_pct'], 3)}% |"
        )

    lines.extend(
        [
            "",
            "## W-RM K4 comparison",
            "",
            "| Case | sym plain | sym W-RM K4 | sym S-RM | "
            "MSE plain | MSE W-RM K4 | MSE S-RM |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in CASES:
        item = result["cases"][case]
        k4 = item["wrm"]["K4"]
        lines.append(
            f"| {case} | "
            f"{fmt(item['plain_symmetry_residual']['mean'])} | "
            f"{fmt(k4['symmetry_residual']['mean'])} | "
            f"{fmt(item['srm_symmetry_residual']['mean'])} | "
            f"{fmt(item['plain_heldout_mse']['mean'])} | "
            f"{fmt(k4['heldout_mse']['mean'])} | "
            f"{fmt(item['srm_heldout_mse']['mean'])} |"
        )

    lines.extend(
        [
            "",
            "## Representation mechanism",
            "",
            "| Case | spectral purity | weight antipodal density | support ARI |",
            "|---|---:|---:|---:|",
        ]
    )
    for case in CASES:
        rep = result["cases"][case]["representation"]
        ari = rep["support_ari"]["mean"] if rep["support_ari"] else None
        lines.append(
            f"| {case} | {fmt(rep['spectral_purity']['mean'])} | "
            f"{fmt(rep['weight_antipodal_density']['mean'])} | {fmt(ari)} |"
        )

    lines.extend(
        [
            "",
            "## Parameters",
            "",
            "| Case | front end | plain | S-RM | W-RM K4 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for case in CASES:
        item = result["cases"][case]
        lines.append(
            f"| {case} | {fmt(item['params']['front_end']['mean'], 1)} | "
            f"{fmt(item['params']['plain']['mean'], 1)} | "
            f"{fmt(item['params']['srm']['mean'], 1)} | "
            f"{fmt(item['wrm']['K4']['student_params']['mean'], 1)} |"
        )

    lines.extend(["", "## QC", ""])
    for name, passed in qc_result["tests"].items():
        lines.append(f"- `{name}`: {'PASS' if passed else 'FAIL'}")
    lines.extend(
        [
            "",
            "These values are new teacher-free estimates on the corrected grid. "
            "They must not be pooled numerically with old C1/C3 residuals measured "
            "on the defective half-open grid.",
            "",
        ]
    )
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    payload = json.loads(INPUT.read_text(encoding="utf-8"))
    records_by_case = defaultdict(list)
    for record in payload["records"]:
        if "error" not in record:
            records_by_case[record["case"]].append(record)
    for records in records_by_case.values():
        records.sort(key=lambda record: record["seed"])

    result = {
        "experiment": "EXP-0011",
        "input": INPUT.name,
        "records": len(payload["records"]),
        "cases": {
            case: aggregate_case(records_by_case[case]) for case in CASES
        },
    }
    qc_result = qc(payload)
    result["qc"] = qc_result
    SUMMARY_JSON.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(payload, result, qc_result)
    print(
        f"QC={'PASS' if qc_result['passed'] else 'FAIL'} "
        f"records={len(payload['records'])} -> {SUMMARY_MD}",
    )
    return 0 if qc_result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
