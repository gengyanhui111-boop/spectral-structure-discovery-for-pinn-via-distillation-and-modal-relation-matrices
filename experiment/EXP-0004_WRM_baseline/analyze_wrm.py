"""EXP-0004 analysis: W-RM baseline vs S-RM structured / plain."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

wrm = json.load(open(os.path.join(HERE, "wrm_results.json")))
srm = json.load(open(os.path.join(ROOT, "results", "raw", "full_results.json")))
mesh = json.load(open(os.path.join(ROOT, "results", "raw", "mesh_convergence.json")))


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return (float(np.mean(v)), float(np.std(v))) if v else (None, None)


def fmt(pair, nd=4):
    return "—" if pair[0] is None else f"{pair[0]:.{nd}f} ± {pair[1]:.{nd}f}"


lines = ["# EXP-0004 · W-RM baseline results", "",
         "First real implementation of the Ψ-NN-style weight-relation baseline claimed",
         "in manuscript_v4 §2.1. HAC average + Euclidean on |W| rows of a width-20",
         "distilled student; same-cluster rows tied as one trainable parameter.",
         "No hard symmetry in W-RM (that is the S-RM mechanism).", ""]

lines += ["## Protocol deviations from the original paper", "",
          "- Original δ=0.1 is calibrated on Ψ-NN's larger/longer-trained network.",
          "  Here it yields 20/20 clusters (no tying) — reported as OFFICIAL, not hidden.",
          "- CALIBRATED modes K2/K4/K8 force a meaningful number of clusters.",
          "- W-RM distilled student width 20 (vs 32 in S-RM) so cluster labels fit",
          "  the reconstructed student; teacher and 250-epoch budget unchanged.",
          "- Full R semantics (sign reversal, permutation) not implemented:",
          "  official pic_parameter.ipynb unavailable in the repository.", ""]

lines += ["## Cluster counts by case × mode (seed 0)", "",
          "| Case | OFFICIAL | K2 | K4 | K8 |",
          "|---|---:|---:|---:|---:|"]
for case in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
    row = [r for r in wrm if r["case"] == case and r["seed"] == 0]
    cnt = {r["mode"]: r["n_clusters"] for r in row}
    lines.append(f"| {case} | {cnt.get('OFFICIAL','—')} | {cnt.get('K2','—')} | "
                 f"{cnt.get('K4','—')} | {cnt.get('K8','—')} |")

lines += ["", "## W-RM by case × mode (mean ± std over 3 seeds)", "",
          "| Case | Mode | Clusters | sym-res ↓ | held-out MSE | transfer MSE | params ↓ |",
          "|---|---|---:|---:|---:|---:|---:|"]
for case in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
    for mode in ["OFFICIAL", "K2", "K4", "K8"]:
        rs = [r for r in wrm if r["case"] == case and r["mode"] == mode]
        if not rs:
            continue
        lines.append(
            f"| {case} | {mode} | {int(np.mean([r['n_clusters'] for r in rs]))} | "
            f"{fmt(agg(rs,'sym_residual'))} | {fmt(agg(rs,'heldout_mse'),5)} | "
            f"{fmt(agg(rs,'transfer_mse'),5)} | {int(np.mean([r['student_params'] for r in rs]))} |")

lines += ["", "## Head-to-head: W-RM (K4) vs S-RM structured vs plain", "",
          "| Case | sym-res plain | sym-res W-RM(K4) | sym-res S-RM | MSE plain | MSE W-RM(K4) | MSE S-RM |",
          "|---|---:|---:|---:|---:|---:|---:|"]
for case in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
    w4 = [r for r in wrm if r["case"] == case and r["mode"] == "K4"]
    ss = [r for r in srm if r["case"] == case]
    lines.append(
        f"| {case} | {fmt(agg(ss,'sym_residual_plain'))} | {fmt(agg(w4,'sym_residual'))} | "
        f"{fmt(agg(ss,'sym_residual_struct'))} | {fmt(agg(ss,'plain_student_mse'),5)} | "
        f"{fmt(agg(w4,'heldout_mse'),5)} | {fmt(agg(ss,'struct_student_mse'),5)} |")

lines += ["", "## Verdict against pre-registered rules", ""]
verdicts = []
for case in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
    w4 = [r for r in wrm if r["case"] == case and r["mode"] == "K4"]
    ss = [r for r in srm if r["case"] == case]
    wsym = agg(w4, "sym_residual")[0]
    ssym = agg(ss, "sym_residual_struct")[0]
    psym = agg(ss, "sym_residual_plain")[0]
    verdicts.append((case, wsym, ssym, psym))
    tag = "S-RM wins" if ssym < wsym else ("W-RM wins" if wsym < ssym else "tie")
    lines.append(f"- {case}: W-RM(K4) sym-res {wsym:.4f} vs S-RM {ssym:.4f} vs plain {psym:.4f} → {tag}")

n_srm_wins = sum(1 for c, w, s, p in verdicts if s < w)
lines += ["", f"S-RM lower symmetry residual in {n_srm_wins}/4 cases vs W-RM(K4).", ""]

out = os.path.join(HERE, "analysis_wrm.md")
open(out, "w").write("\n".join(lines))
print("\n".join(lines))
print("\n->", out)
