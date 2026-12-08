"""Does swapping in the 4e4-converged teacher runs change the I04 conclusion?

Two coupled views:
  A) teacher-only: 15 conditions, replacing 5 parent teachers with their V runs,
     recompute cross-seed ARI at K=2 (Ward/Euclidean, frozen setting).
  B) mixed-budget: keep student runs unchanged (all 2e4), so student ARI is
     unaffected by construction; reported for completeness.

Descriptive only. The 5 V runs are NOT independent of their parents; this is a
QC sensitivity analysis, not a new sample.
"""
import csv
import json
from itertools import combinations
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


def all_conditions():
    conds = []
    for base in (EXP1, EXP2):
        m = json.loads((base / "run_matrix.json").read_text())
        for r in m["runs"]:
            p = base / "results" / f"{r['run_id']}.json"
            if p.exists():
                conds.append(dict(run_id=r["run_id"], seed=r["seed"],
                                  activation=r["activation"], record=json.loads(p.read_text()),
                                  teacher_source=r["run_id"]))
    return conds


def main():
    conds = all_conditions()
    matrix = json.loads((HERE / "run_matrix.json").read_text())
    parent_to_v = {r["parent"]: r["run_id"] for r in matrix["runs"]}

    def teacher_clusters(run_id):
        for base in (HERE, EXP1, EXP2):
            p = base / "results" / f"{run_id}.json"
            if p.exists():
                return json.loads(p.read_text())["artifacts"]["teacher"]["clusters"]
        return None

    scenarios = {}
    for tag, replace in (("as_is_2e4", False), ("with_4e4_teachers", True)):
        pair = []
        for a, b in combinations(conds, 2):
            if a["activation"] != b["activation"]:
                continue
            ca = teacher_clusters(parent_to_v[a["run_id"]] if replace and a["run_id"] in parent_to_v else a["run_id"])
            cb = teacher_clusters(parent_to_v[b["run_id"]] if replace and b["run_id"] in parent_to_v else b["run_id"])
            if ca is None or cb is None:
                continue
            for layer in ("L0", "L1", "L2"):
                pair.append(dict(layer=layer, run_a=a["run_id"], run_b=b["run_id"],
                                 ari=ari(ca[layer], cb[layer])))
        vals = [p["ari"] for p in pair]
        per_layer = {}
        for layer in ("L0", "L1", "L2"):
            v = [p["ari"] for p in pair if p["layer"] == layer]
            per_layer[layer] = dict(n=len(v), mean=round(float(np.mean(v)), 4),
                                    std=round(float(np.std(v)), 4),
                                    gt_0_3=sum(1 for x in v if x > 0.3))
        scenarios[tag] = dict(n_pairs=len(pair), mean=round(float(np.mean(vals)), 4),
                              std=round(float(np.std(vals)), 4),
                              frac_near_zero=round(float(np.mean([abs(x) <= 0.2 for x in vals])), 3),
                              frac_gt_0_3=round(float(np.mean([x > 0.3 for x in vals])), 3),
                              per_layer=per_layer)

    out = dict(n_conditions=len(conds), scenarios=scenarios,
               note="V runs replace only the teacher of their parent; students unchanged. "
                    "V runs are QC rechecks of the same conditions, not new samples.")
    (HERE / "analysis_impact.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
