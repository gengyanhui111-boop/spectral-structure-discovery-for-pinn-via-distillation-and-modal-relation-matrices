"""Run all four cases x 5 seeds. Writes results/raw/full_results.json."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from method import cases
from method.pipeline import run_case

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "raw")
os.makedirs(out_dir, exist_ok=True)
records = []
for cname, fn in cases.CASES.items():
    for seed in [0, 1, 2, 3, 4]:
        t0 = time.time()
        try:
            r = run_case(fn, seed=seed, verbose=True)
            r["wall_seconds"] = round(time.time() - t0, 1)
            records.append(r)
        except Exception as e:
            print(f"FAILED {cname} seed {seed}: {e}", file=sys.stderr)
            records.append(dict(case=cname, seed=seed, error=str(e)))
json.dump(records, open(os.path.join(out_dir, "full_results.json"), "w"), indent=2)
print(f"\nDONE: {len(records)} records -> {out_dir}/full_results.json")
