"""EXP-0005 runner: (A) extend main table seeds 3/4; (B) C4 label-noise robustness.

Both parts reuse method.pipeline.run_case unchanged. Only the case_fn passed
to run_case is wrapped for noise injection, so teacher/distillation/finetune
budgets and all metrics are identical to the clean protocol.
"""
import json, os, sys, time
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
from method import cases
from method.pipeline import run_case

EXP = os.path.join(BASE, "Experiment", "EXP-0005_robustness")
RAW = os.path.join(BASE, "results", "raw")


def run_main_seeds():
    """Append seeds 3/4 to the existing 12-record main table."""
    path = os.path.join(RAW, "full_results.json")
    records = json.load(open(path))
    assert len(records) == 12, f"expected 12 backup records, got {len(records)}"
    existing = {(r["case"], r["seed"]) for r in records}
    for cname, fn in cases.CASES.items():
        for seed in (3, 4):
            if (cname, seed) in existing:
                print(f"SKIP existing {cname} seed {seed}")
                continue
            t0 = time.time()
            r = run_case(fn, seed=seed, verbose=False)
            r["wall_seconds"] = round(time.time() - t0, 1)
            records.append(r)
            print(f"OK {cname} seed {seed} {r['wall_seconds']}s", flush=True)
    json.dump(records, open(path, "w"), indent=2)
    print(f"main table -> {len(records)} records")
    return records


def noisy_c4(level):
    """Return a case_fn that adds Gaussian noise to C4 TRAINING labels only."""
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


def run_noise():
    recs = []
    for level in (0.01, 0.05):
        fn = noisy_c4(level)
        for seed in (0, 1, 2):
            t0 = time.time()
            r = run_case(fn, seed=seed, verbose=False)
            r["wall_seconds"] = round(time.time() - t0, 1)
            r["noise_level"] = level
            recs.append(r)
            print(f"OK noise={level} seed={seed} {r['wall_seconds']}s "
                  f"sym p={r['sym_residual_plain']} s={r['sym_residual_struct']} "
                  f"mse p={r['plain_student_mse']} s={r['struct_student_mse']}", flush=True)
    out = os.path.join(EXP, "noise_results.json")
    json.dump(recs, open(out, "w"), indent=2)
    print(f"noise -> {out}")
    return recs


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("main", "all"):
        run_main_seeds()
    if which in ("noise", "all"):
        run_noise()
    print("DONE", which)
