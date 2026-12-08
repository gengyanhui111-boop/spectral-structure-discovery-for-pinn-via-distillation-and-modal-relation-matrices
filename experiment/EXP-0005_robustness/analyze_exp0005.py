"""EXP-0005 analysis: 5-seed main table + C4 label-noise robustness.

All decision rules are from brief.md (frozen before running).
"""
import json, os, sys
import numpy as np
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(BASE, "Experiment", "EXP-0005_robustness")

full = json.load(open(os.path.join(BASE, "results", "raw", "full_results.json")))
bak = json.load(open(os.path.join(EXP, "full_results.backup_12.json")))
noise = json.load(open(os.path.join(EXP, "noise_results.json")))
valid = [r for r in full if "error" not in r]

lines = ["# EXP-0005 analysis", ""]

# ---- A. 5 seeds ----
lines += ["## A. Main table: 5 seeds", "",
          f"records={len(valid)} (expected 20); cases={sorted(set(r['case'] for r in valid))}; "
          f"seeds={sorted(set(r['seed'] for r in valid))}", ""]
bycase = defaultdict(list)
for r in valid:
    bycase[r["case"]].append(r)

lines += ["| Case | sym plain | sym struct | MSE plain | MSE struct | transfer plain | transfer struct | "
          "sym struct<plain (n/5) | MSE struct≤plain (n/5) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for c, rs in sorted(bycase.items()):
    def f(k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return f"{np.mean(v):.4f}±{np.std(v):.4f}" if v else "—"
    nsym = sum(1 for r in rs if r["sym_residual_struct"] < r["sym_residual_plain"])
    nmse = sum(1 for r in rs if r["struct_student_mse"] <= r["plain_student_mse"])
    lines.append(f"| {c} | {f('sym_residual_plain')} | {f('sym_residual_struct')} | "
                 f"{f('plain_student_mse')} | {f('struct_student_mse')} | "
                 f"{f('plain_transfer_mse')} | {f('struct_transfer_mse')} | {nsym}/5 | {nmse}/5 |")

# direction consistency vs 3-seed backup
lines += ["", "### Direction consistency: new seeds 3/4 vs original 0/1/2", ""]
new = [r for r in valid if r["seed"] >= 3]
old = [r for r in bak if "error" not in r]
for c in sorted(bycase):
    oldc = [r for r in old if r["case"] == c]
    newc = [r for r in new if r["case"] == c]
    if not newc or not oldc:
        continue
    old_symgain = 1 - np.mean([r["sym_residual_struct"] for r in oldc]) / np.mean([r["sym_residual_plain"] for r in oldc])
    new_symgain = 1 - np.mean([r["sym_residual_struct"] for r in newc]) / np.mean([r["sym_residual_plain"] for r in newc])
    old_mse = 1 - np.mean([r["struct_student_mse"] for r in oldc]) / np.mean([r["plain_student_mse"] for r in oldc])
    new_mse = 1 - np.mean([r["struct_student_mse"] for r in newc]) / np.mean([r["plain_student_mse"] for r in newc])
    flag = "OK" if (old_symgain > 0) == (new_symgain > 0) else "FLIP"
    lines.append(f"- {c}: sym gain old={old_symgain:+.1%} new={new_symgain:+.1%} [{flag}]; "
                 f"MSE gain old={old_mse:+.1%} new={new_mse:+.1%}")

# ---- B. noise ----
clean_c4 = [r for r in valid if r["case"] == "C4_darcy_sem" and r["seed"] in (0, 1, 2)]
lines += ["", "## B. C4 label-noise robustness", "",
          "Clean baseline = C4 seeds 0/1/2 from the main table. Noise applied to TRAINING labels only.", "",
          "| noise | seed | sym plain | sym struct | held-out MSE plain | held-out MSE struct | transfer plain | transfer struct |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
for level in (0.0, 0.01, 0.05):
    rs = clean_c4 if level == 0.0 else [r for r in noise if r["noise_level"] == level]
    for r in rs:
        lines.append(f"| {level:.0%} | {r['seed']} | {r['sym_residual_plain']:.5f} | "
                     f"{r['sym_residual_struct']:.5f} | {r['plain_student_mse']:.6f} | "
                     f"{r['struct_student_mse']:.6f} | {r['plain_transfer_mse']:.6f} | "
                     f"{r['struct_transfer_mse']:.6f} |")

lines += ["", "### Frozen decision rules", ""]
for level in (0.01, 0.05):
    rs = [r for r in noise if r["noise_level"] == level]
    nsym = sum(1 for r in rs if r["sym_residual_struct"] < r["sym_residual_plain"])
    nmse = sum(1 for r in rs if r["struct_student_mse"] <= r["plain_student_mse"] * 1.10)
    sym_gain = 1 - np.mean([r["sym_residual_struct"] for r in rs]) / np.mean([r["sym_residual_plain"] for r in rs])
    mse_gain = 1 - np.mean([r["struct_student_mse"] for r in rs]) / np.mean([r["plain_student_mse"] for r in rs])
    r1 = "PASS" if nsym >= 2 else "FAIL"
    r2 = "PASS" if nmse >= 2 else "FAIL"
    lines.append(f"- {level:.0%}: rule1 sym struct<plain {nsym}/3 -> {r1}; "
                 f"rule2 MSE struct≤plain×1.10 {nmse}/3 -> {r2}; "
                 f"mean sym gain={sym_gain:+.1%}, mean MSE gain={mse_gain:+.1%}")

out = os.path.join(EXP, "analysis_exp0005.md")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("\n->", out)
