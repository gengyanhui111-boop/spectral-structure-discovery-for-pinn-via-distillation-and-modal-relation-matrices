"""Full 5-case x 5-seed sweep with PINN teacher. Writes to EXP-0009."""
import json, os, sys, time
ROOT = "/Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project"
sys.path.insert(0, ROOT)
from method import cases
from method.pipeline import run_case

out_dir = os.path.join(ROOT, "experiment", "EXP-0009_pinn_teacher")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "full_results_pinn.json")
records = []
for cname, fn in cases.CASES.items():
    for seed in [0, 1, 2, 3, 4]:
        t0 = time.time()
        try:
            r = run_case(fn, seed=seed, verbose=False)
            r["wall_seconds"] = round(time.time() - t0, 1)
            r["teacher_mode"] = "pinn"
            records.append(r)
            print(f"OK {cname} seed {seed}: teacher_mse={r.get('teacher_mse')} "
                  f"sym {r.get('sym_residual_plain')}->{r.get('sym_residual_struct')} "
                  f"({r['wall_seconds']}s)", flush=True)
        except Exception as e:
            print(f"FAILED {cname} seed {seed}: {e}", file=sys.stderr, flush=True)
            records.append(dict(case=cname, seed=seed, error=str(e)))
        json.dump(records, open(out, "w"), indent=2)  # incremental save
print(f"\nDONE: {len(records)} records -> {out}", flush=True)
