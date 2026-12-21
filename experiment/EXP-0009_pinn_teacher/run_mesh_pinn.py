"""EXP-0009 (route B): C4 SEM p-refinement study with a genuine PINN teacher.

Mirrors scripts/run_mesh_convergence.py but writes into EXP-0009 so the
original supervised-teacher results are preserved. The SEM solver
discretization records are reused from the pre-route-B file because they do
not involve a teacher; only the teacher->distill->extract->reconstruct
pipeline is rerun at every resolution with seeds {0,1,2}.

Run: OMP_NUM_THREADS=2 TEACHER_MODE=pinn PINN_EPOCHS=3000 PINN_W_OBS=3.0 \
     PYTHONPATH=. <venv>/bin/python experiment/EXP-0009_pinn_teacher/run_mesh_pinn.py
"""
import json
import os
import sys
import time
from functools import partial

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
from method import cases
from method.pipeline import run_case

OUT = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(BASE, "results", "raw", "mesh_convergence.json")

LEVELS = [5, 7, 9, 11]
SEEDS = [0, 1, 2]
DT = 0.1
T_TRAIN = 0.4
T_TRANSFER = 0.8


def agg(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return {"mean": float(np.mean(v)), "std": float(np.std(v))} if v else None


def main():
    old = json.load(open(OLD))
    discretization = old["discretization"]  # teacher-independent

    pipeline = []
    for N in LEVELS:
        t0 = time.time()
        rows = []
        for seed in SEEDS:
            case_fn = partial(cases.darcy_sem, n=N + 1, n_elem=1)
            r = run_case(case_fn, seed=seed, verbose=False)
            r["mesh_N"] = N
            r["teacher_mode"] = "pinn"
            rows.append(r)
            print(f"N={N:2d} seed={seed}  sym {r['sym_residual_plain']:.4f}->"
                  f"{r['sym_residual_struct']:.4f}  MSE {r['plain_student_mse']:.5f}->"
                  f"{r['struct_student_mse']:.5f}  "
                  f"distill_gain {r['distill_sym_gain_pct']:.1f}%", flush=True)
        keys = ["sym_residual_plain", "sym_residual_struct", "plain_student_mse",
                "struct_student_mse", "plain_transfer_mse", "struct_transfer_mse",
                "distill_sym_gain_pct", "direct_sym_residual", "distilled_sym_residual"]
        pipeline.append({
            "N": N,
            "pressure_dof": N * N,
            "train_nodes": int(rows[0]["node_count"]),
            "seeds": SEEDS,
            "stats": {k: agg([r.get(k) for r in rows]) for k in keys},
            "records": rows,
            "wall_seconds": round(time.time() - t0, 1),
        })

    payload = dict(
        experiment="EXP-0009", teacher_mode="pinn",
        levels=LEVELS, seeds=SEEDS, dt=old["dt"],
        t_train=old["t_train"], t_transfer=old["t_transfer"],
        discretization=discretization, pipeline=pipeline,
        note="SEM solver discretization reused from pre-route-B run "
             "(teacher-independent); pipeline rerun with genuine PINN teacher.",
    )
    out = os.path.join(OUT, "mesh_convergence_pinn.json")
    json.dump(payload, open(out, "w"), indent=2)
    print(f"\nDONE -> {out}")


if __name__ == "__main__":
    main()
