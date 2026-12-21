"""EXP-0009 (route B): C4 label-noise robustness with a genuine PINN teacher.

Mirrors EXP-0005 run_noise() but writes into EXP-0009 so the original
supervised-teacher results are preserved. All case data, budgets, noise seed
and metric definitions are unchanged; only the teacher identity differs.

Run: OMP_NUM_THREADS=2 TEACHER_MODE=pinn PINN_EPOCHS=3000 PINN_W_OBS=3.0 \
     PYTHONPATH=. <venv>/bin/python experiment/EXP-0009_pinn_teacher/run_noise_pinn.py
"""
import json
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
from method import cases
from method.pipeline import run_case

OUT = os.path.dirname(os.path.abspath(__file__))


def noisy_c4(level):
    """C4 with Gaussian noise injected into TRAINING labels only."""
    base = cases.CASES["C4"]

    def fn():
        X, Y, Xt, Yt, X2, Y2, meta = base()
        y = np.asarray(Y, dtype=float)
        sigma = float(level) * float(np.std(y))
        rng = np.random.default_rng(777)
        Yn = y + rng.normal(0.0, sigma, size=y.shape)
        meta = dict(meta)
        meta["noise_level"] = float(level)
        meta["noise_sigma"] = sigma
        meta["noise_seed"] = 777
        return X, Yn, Xt, Yt, X2, Y2, meta
    return fn


def main():
    recs = []
    for level in (0.01, 0.05):
        fn = noisy_c4(level)
        for seed in (0, 1, 2):
            t0 = time.time()
            r = run_case(fn, seed=seed, verbose=False)
            r["wall_seconds"] = round(time.time() - t0, 1)
            r["noise_level"] = level
            r["teacher_mode"] = "pinn"
            recs.append(r)
            print(f"OK noise={level} seed={seed} {r['wall_seconds']}s "
                  f"sym p={r['sym_residual_plain']} s={r['sym_residual_struct']} "
                  f"mse p={r['plain_student_mse']} s={r['struct_student_mse']}",
                  flush=True)
    out = os.path.join(OUT, "noise_results_pinn.json")
    json.dump(recs, open(out, "w"), indent=2)
    print(f"noise -> {out}")


if __name__ == "__main__":
    main()
