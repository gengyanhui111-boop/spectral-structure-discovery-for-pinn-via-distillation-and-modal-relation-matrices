"""EXP-0007: non-manufactured Darcy case (C5), five seeds.

Truth = converged SEM solution (N_ref=13) of an independent two-center Gaussian
source, interpolated onto the coarse N=7 GLL pressure nodes used for training.
No manufactured pressure/forcing pair is used anywhere.

Run: PYTHONPATH=. <venv>/bin/python experiment/EXP-0007_real_source_darcy/run.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from method import cases
from method.pipeline import run_case

OUT = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    seeds = [0, 1, 2, 3, 4]
    source_hashes = {}
    for rel in ["method/cases.py", "method/sem/solver.py", "method/pipeline.py", "method/common.py"]:
        p = os.path.join(ROOT, rel)
        source_hashes[rel] = sha256(p)

    rows = []
    t0 = time.time()
    for seed in seeds:
        ts = time.time()
        r = run_case(cases.darcy_source_sem, seed=seed, verbose=False)
        r["wall_seconds"] = round(time.time() - ts, 1)
        rows.append(r)
        print(f"seed={seed} sym {r['sym_residual_plain']:.4f}->{r['sym_residual_struct']:.4f} "
              f"MSE {r['plain_student_mse']:.5f}->{r['struct_student_mse']:.5f} "
              f"distill {r['distill_sym_gain_pct']}%", flush=True)

    sym_plain = np.array([r["sym_residual_plain"] for r in rows])
    sym_struct = np.array([r["sym_residual_struct"] for r in rows])
    mse_plain = np.array([r["plain_student_mse"] for r in rows])
    mse_struct = np.array([r["struct_student_mse"] for r in rows])
    sym_gain = 100 * (1 - sym_struct / (sym_plain + 1e-14))
    mse_gain = 100 * (1 - mse_struct / mse_plain)
    distill = np.array([r["distill_sym_gain_pct"] for r in rows])

    summary = dict(
        case="C5_darcy_source", n_seeds=len(seeds),
        sym_gain_mean=round(float(sym_gain.mean()), 2),
        sym_gain_std=round(float(sym_gain.std()), 2),
        sym_struct_all_zero=bool(np.all(sym_struct == 0.0)),
        mse_gain_mean=round(float(mse_gain.mean()), 2),
        mse_gain_std=round(float(mse_gain.std()), 2),
        mse_gain_positive_count=int(np.sum(mse_gain > 0)),
        distill_gain_mean=round(float(distill.mean()), 2),
        distill_gain_negative_count=int(np.sum(distill < 0)),
        wall_seconds_total=round(time.time() - t0, 1),
    )
    payload = dict(experiment="EXP-0007", summary=summary,
                   source_hashes=source_hashes, records=rows)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSUMMARY:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nWrote {OUT}/results.json")


if __name__ == "__main__":
    main()
