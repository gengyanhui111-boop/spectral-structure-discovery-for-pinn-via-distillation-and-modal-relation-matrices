"""EXP-0003: compare 2e4 (parent) vs 4e4 (V) teacher runs on 5 conditions.

Reports convergence QC for each, plus whether L2 / symmetry / cluster labels
change materially after doubling teacher steps. Descriptive only.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / "EXP-0001_I04_pilot"
EXP2 = HERE.parent / "EXP-0002_I04_confirm"


def ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    pa = sum(c * (c - 1) // 2 for c in np.bincount(a))
    pb = sum(c * (c - 1) // 2 for c in np.bincount(b))
    ct = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=int)
    for x, y in zip(a, b):
        ct[x, y] += 1
    pab = sum(c * (c - 1) // 2 for c in ct.ravel())
    total = n * (n - 1) // 2
    exp = pa * pb / total
    maximum = (pa + pb) / 2
    return float((pab - exp) / (maximum - exp + 1e-12))


def find_record(run_id):
    for base in (HERE, EXP1, EXP2):
        p = base / "results" / f"{run_id}.json"
        if p.exists():
            return json.loads(p.read_text()), base
    return None, None


def conv(base, run_id, role="teacher"):
    """Read convergence rel-change from the run's loss CSV."""
    q = f"Laplace_I04_{run_id}_distill_EXP"
    suf = "_student" if role == "student" else ""
    for sub in ("code/Results", "Results"):
        p = base / sub / q / "Loss" / f"{q}_loss_PINN{suf}.csv"
        if p.exists():
            v = np.array([float(r["loss"]) for r in csv.DictReader(open(p))])
            w = min(500, len(v) // 10)
            prev = np.median(v[-2*w:-w]); last = np.median(v[-w:])
            return dict(n=len(v), rel=float(abs(last-prev)/(abs(prev)+1e-12)),
                        passed=bool(abs(last-prev)/(abs(prev)+1e-12) < 0.10))
    return dict(n=0, rel=float("nan"), passed=False)


def main():
    matrix = json.loads((HERE / "run_matrix.json").read_text())
    rows = []
    for r in matrix["runs"]:
        new, base_new = find_record(r["run_id"])
        old, base_old = find_record(r["parent"])
        if new is None or old is None:
            rows.append(dict(v_id=r["run_id"], parent=r["parent"], status="missing",
                             new_exists=new is not None, old_exists=old is not None))
            continue
        row = dict(v_id=r["run_id"], parent=r["parent"], status="ok",
                   seed=r["seed"], activation=r["activation"],
                   new_steps=new["steps"], old_steps=old["steps"],
                   new_ratio=new.get("train_ratio"),
                   conv_new=conv(base_new, r["run_id"], "teacher")["rel"],
                   conv_old=conv(base_old, r["parent"], "teacher")["rel"],
                   pass_new=conv(base_new, r["run_id"], "teacher")["passed"],
                   pass_old=conv(base_old, r["parent"], "teacher")["passed"])
        for role in ("teacher", "student"):
            for metric in ("l2", "symmetry_residual"):
                nv = new["artifacts"][role]["functional"][metric]
                ov = old["artifacts"][role]["functional"][metric]
                row[f"{role}_{metric}_new"] = round(float(nv), 6)
                row[f"{role}_{metric}_old"] = round(float(ov), 6)
                row[f"{role}_{metric}_delta_pct"] = round(100 * (nv - ov) / (ov + 1e-12), 1)
        # cluster stability of teacher across budgets, per layer
        for layer in ("L0", "L1", "L2"):
            cn = new["artifacts"]["teacher"]["clusters"][layer]
            co = old["artifacts"]["teacher"]["clusters"][layer]
            row[f"teacher_{layer}_ari"] = round(ari(co, cn), 3) if len(cn) == len(co) else None
        rows.append(row)

    with open(HERE / "convergence_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    summary = dict(
        planned=len(matrix["runs"]), completed=len(ok),
        teacher_pass_new=sum(1 for r in ok if r.get("pass_new")),
        teacher_pass_old=sum(1 for r in ok if r.get("pass_old")),
        per_condition={r["v_id"]: dict(
            conv_old=round(r.get("conv_old", float("nan")), 4),
            conv_new=round(r.get("conv_new", float("nan")), 4),
            pass_old=r.get("pass_old"), pass_new=r.get("pass_new"),
            teacher_l2_delta_pct=r.get("teacher_l2_delta_pct"),
            teacher_sym_delta_pct=r.get("teacher_symmetry_residual_delta_pct"),
            cluster_ari={l: r.get(f"teacher_{l}_ari") for l in ("L0", "L1", "L2")},
        ) for r in ok},
    )
    (HERE / "analysis_convergence.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
