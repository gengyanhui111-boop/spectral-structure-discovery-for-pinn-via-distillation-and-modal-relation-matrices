"""Aggregate full_results.json into per-case summary with mean +/- std."""
import json, os, sys
import numpy as np

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
recs = json.load(open(os.path.join(base, "results", "raw", "full_results.json")))
valid = [r for r in recs if "error" not in r]
keys_num = ["support_ari", "sym_residual_plain", "sym_residual_struct",
            "plain_student_mse", "struct_student_mse",
            "plain_transfer_mse", "struct_transfer_mse",
            "sparsity_ratio", "compression_ratio"]

from collections import defaultdict
bycase = defaultdict(list)
for r in valid:
    bycase[r["case"]].append(r)

all_seeds = sorted(set(r["seed"] for r in valid))
lines = ["# Full-pipeline results: SpeRM (structure-constrained student) vs plain student", "",
         f"All numbers mean ± std over {len(all_seeds)} seeds {all_seeds}. Same teacher and distillation budget per case.", "",
         "| Case | Structure | sym-res plain | sym-res struct | MSE plain | MSE struct | transfer plain | transfer struct | support ARI | sparsity | compression |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for case, rs in bycase.items():
    def fmt(k):
        vals = [r[k] for r in rs if r.get(k) is not None]
        if not vals:
            return "—"
        return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
    r0 = rs[0]
    lines.append(f"| {case} | {r0['structure']} | {fmt('sym_residual_plain')} | {fmt('sym_residual_struct')} | "
                 f"{fmt('plain_student_mse')} | {fmt('struct_student_mse')} | "
                 f"{fmt('plain_transfer_mse')} | {fmt('struct_transfer_mse')} | "
                 f"{fmt('support_ari')} | {fmt('sparsity_ratio')} | {fmt('compression_ratio')} |")

# paired improvements
lines += ["", "## Paired improvements (structure vs plain)", "",
          "| Case | symmetry residual ↓ | student MSE ↓ | transfer MSE ↓ |",
          "|---|---:|---:|---:|"]
for case, rs in bycase.items():
    def ratio(k):
        p = [r[k] for r in rs if r.get(k) is not None]
        s = [r["struct_" + k.split("_", 1)[1]] for r in rs]
        if not p or not s:
            return "—"
        return f"{100*(1-np.mean(s)/np.mean(p)):+.1f}%"
    rp = [r["sym_residual_plain"] for r in rs if r.get("sym_residual_plain") is not None]
    rs_ = [r["sym_residual_struct"] for r in rs if r.get("sym_residual_struct") is not None]
    symimp = f"{100*(1-np.mean(rs_)/np.mean(rp)):+.1f}%" if rp else "—"
    lines.append(f"| {case} | {symimp} | {ratio('plain_student_mse')} | {ratio('plain_transfer_mse')} |")

# Ablation: is distillation necessary for structure extraction?
# Fair control: direct-trained student has the SAME width and epoch budget.
lines += ["", "## Ablation: distillation vs direct supervision (fair control)", "",
          "Direct control: student of identical width trained for the same number",
          "of epochs on true labels, without a teacher. `sym gain > 0` means",
          "distillation produced a cleaner symmetry signature than direct training.", "",
          "| Case | support ARI (direct) | support ARI (distilled) | sym residual direct | sym residual distilled | distill sym gain |",
          "|---|---:|---:|---:|---:|---:|"]
for case, rs in bycase.items():
    def f(k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "—"
    lines.append(f"| {case} | {f('direct_support_ari')} | {f('support_ari')} | "
                 f"{f('direct_sym_residual')} | {f('distilled_sym_residual')} | {f('distill_sym_gain_pct')} |")

# C4 resolution convergence (p-refinement), if the companion study has run
mesh_path = os.path.join(base, "results", "raw", "mesh_convergence.json")
if os.path.exists(mesh_path):
    mc = json.load(open(mesh_path))
    lines += ["", "## C4 SEM resolution convergence (p-refinement)", "",
              "Single spectral element; N is the polynomial degree. Full pipeline rerun",
              "at each resolution with the same 3 seeds. Detailed report: `mesh_convergence.md`.", "",
              "| N | pressure DOF | p-L2 (solver) | sym-res plain | sym-res structured | distill gain |",
              "|---:|---:|---:|---:|---:|---:|"]
    for d, p in zip(mc["discretization"], mc["pipeline"]):
        def fs(st, k, nd=4):
            s = st["stats"][k]
            return f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f}" if s else "—"
        lines.append(f"| {d['N']} | {d['pressure_dof']} | {d['p_L2']:.3e} | "
                     f"{fs(p, 'sym_residual_plain')} | {fs(p, 'sym_residual_struct')} | "
                     f"{fs(p, 'distill_sym_gain_pct')} |")

out = os.path.join(base, "results", "summary.md")
open(out, "w").write("\n".join(lines))
print("\n".join(lines))
print("\n->", out)
