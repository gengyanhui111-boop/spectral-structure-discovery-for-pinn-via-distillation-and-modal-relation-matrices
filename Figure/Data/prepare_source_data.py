"""Build tidy source tables for the three paper figures from authoritative JSON.

Run from anywhere: the script resolves paths relative to psi-nn-project/.
No values are rounded or imputed; zero symmetry residuals stay zero.
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results" / "raw"
FIG = BASE / "Figure" / "Data"

LABELS = {
    "C1_burgers": "C1 Burgers",
    "C2_poisson_disk": "C2 Poisson",
    "C3_wave": "C3 Wave",
    "C4_darcy_sem": "C4 Darcy SEM",
}


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(BASE), f"({len(rows)} rows)")


def main():
    full = json.loads((RESULTS / "full_results.json").read_text())
    mesh = json.loads((RESULTS / "mesh_convergence.json").read_text())

    # FIG-0001: paired structure-constraint outcomes, every seed kept
    r1 = []
    for rec in full:
        if rec.get("case") not in LABELS or "error" in rec:
            continue
        p, s = rec["sym_residual_plain"], rec["sym_residual_struct"]
        r1.append({
            "case": rec["case"],
            "case_label": LABELS[rec["case"]],
            "seed": rec["seed"],
            "sym_plain": p,
            "sym_struct": s,
            "sym_reduction_pct": 100.0 * (1.0 - s / p) if p else "",
            "mse_plain": rec["plain_student_mse"],
            "mse_struct": rec["struct_student_mse"],
            "transfer_plain": rec["plain_transfer_mse"],
            "transfer_struct": rec["struct_transfer_mse"],
        })
    write_csv(FIG / "FIG-0001_结构约束主结果/data/fig1_data.csv",
              ["case", "case_label", "seed", "sym_plain", "sym_struct",
               "sym_reduction_pct", "mse_plain", "mse_struct",
               "transfer_plain", "transfer_struct"], r1)

    # FIG-0002: fair distillation ablation, every seed kept
    r2 = []
    for rec in full:
        if rec.get("case") not in LABELS or "error" in rec:
            continue
        r2.append({
            "case": rec["case"],
            "case_label": LABELS[rec["case"]],
            "seed": rec["seed"],
            "direct_sym": rec["direct_sym_residual"],
            "distilled_sym": rec["distilled_sym_residual"],
            "distill_gain_pct": rec["distill_sym_gain_pct"],
            "direct_support_ari": rec.get("direct_support_ari") or "",
            "distilled_support_ari": rec.get("support_ari") or "",
        })
    write_csv(FIG / "FIG-0002_蒸馏消融/data/fig2_data.csv",
              ["case", "case_label", "seed", "direct_sym", "distilled_sym",
               "distill_gain_pct", "direct_support_ari", "distilled_support_ari"], r2)

    # FIG-0003: solver convergence + pipeline, one row per (N, seed).
    disc = {d["N"]: d for d in mesh["discretization"]}
    r3 = []
    for block in mesh["pipeline"]:
        N = block["N"]
        d = disc[N]
        for rec in block["records"]:
            r3.append({
                "N": N,
                "pressure_dof": d["pressure_dof"],
                "p_L2": d["p_L2"],
                "u_L2": d["u_L2"],
                "seed": rec["seed"],
                "train_nodes": rec["node_count"],
                "sym_plain": rec["sym_residual_plain"],
                "sym_struct": rec["sym_residual_struct"],
                "mse_plain": rec["plain_student_mse"],
                "mse_struct": rec["struct_student_mse"],
                "distill_gain_pct": rec["distill_sym_gain_pct"],
            })
    write_csv(FIG / "FIG-0003_SEM分辨率收敛/data/fig3_data.csv",
              ["N", "pressure_dof", "p_L2", "u_L2", "seed", "train_nodes",
               "sym_plain", "sym_struct", "mse_plain", "mse_struct",
               "distill_gain_pct"], r3)


if __name__ == "__main__":
    main()
