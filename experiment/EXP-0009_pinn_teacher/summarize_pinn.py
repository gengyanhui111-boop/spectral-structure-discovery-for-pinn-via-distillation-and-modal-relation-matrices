"""Recompute every manuscript number from the route-B (PINN teacher) JSONs.

Reads only EXP-0009 results; never touches the old supervised-teacher data.
Missing input files are skipped so this can be run while jobs are in flight.
Output: EXP-0009/summary_pinn.md — the single source of truth for updating
manuscript_v5_nc.tex / supplementary_nc.tex / figures.
"""
import json
import os
from collections import defaultdict

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "main": "full_results_pinn.json",
    "wrm": "wrm_results_pinn.json",
    "rep": "results_pinn.json",
    "mesh": "mesh_convergence_pinn.json",
    "noise": "noise_results_pinn.json",
}


def load(key):
    p = os.path.join(OUT, FILES[key])
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def ms(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}"


def gain(plain, struct):
    p = [x for x in plain if x is not None and np.isfinite(x)]
    s = [x for x in struct if x is not None and np.isfinite(x)]
    if not p or not s or not np.mean(p):
        return "—"
    return f"{100 * (1 - np.mean(s) / np.mean(p)):+.1f}%"


def main():
    data = {k: load(k) for k in FILES}
    main_rows = [r for r in (data["main"] or []) if "error" not in r]
    bycase = defaultdict(list)
    for r in main_rows:
        bycase[r["case"]].append(r)
    L = ["# Route B (PINN teacher) — recomputed manuscript numbers", "",
         f"Main-table records: {len(main_rows)}; files present: "
         + ", ".join(k for k, v in data.items() if v is not None), ""]

    # ---------- Table 1 ----------
    L += ["## Table 1 — symmetry & accuracy (5 seeds, C1–C4)", "",
          "| Case | sym-res plain→struct | sym gain | MSE plain→struct | MSE gain (ratio of means) | compression |",
          "|---|---|---|---|---|---|"]
    for c, full in [("C1", "C1_burgers"), ("C2", "C2_poisson_disk"),
                    ("C3", "C3_wave"), ("C4", "C4_darcy_sem")]:
        rs = bycase.get(full, [])
        sp = [r["sym_residual_plain"] for r in rs]
        ss = [r["sym_residual_struct"] for r in rs]
        mp = [r["plain_student_mse"] for r in rs]
        mst = [r["struct_student_mse"] for r in rs]
        cp = [r["compression_ratio"] for r in rs if r.get("compression_ratio")]
        L.append(f"| {c} | {np.mean(sp):.4f} → **{np.mean(ss):.4f}** | {gain(sp, ss)} | "
                 f"{np.mean(mp):.4f} → {np.mean(mst):.4f} | {gain(mp, mst)} | "
                 f"{np.mean(cp):.2f}× |")
        if c == "C1":
            per = [100 * (1 - s / p) for p, s in zip(mp, mst)]
            mean_per = [100 * (1 - r["direct_sym_residual"] / r["distilled_sym_residual"])
                        for r in rs if r.get("direct_sym_residual")]
            L.append("")
            L.append("C1 per-seed MSE gain (%): " + ", ".join(f"{x:+.1f}" for x in per)
                     + f"; mean of per-seed gains {np.mean(per):+.1f}%.")
    L.append("")

    # ---------- SI Table 1 / Table 2 ablation ----------
    L += ["## SI Tables 1–2 — transfer and distillation ablation (5 seeds)", "",
          "| Case | transfer plain→struct | transfer gain | direct sym-res | distilled sym-res | distill gain (mean ± std) |",
          "|---|---|---|---|---|---|"]
    for c in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
        rs = bycase.get(c, [])
        if not rs:
            continue
        tp = [r.get("plain_transfer_mse") for r in rs]
        ts = [r.get("struct_transfer_mse") for r in rs]
        ds = [r.get("direct_sym_residual") for r in rs]
        dis = [r.get("distilled_sym_residual") for r in rs]
        g = [r.get("distill_sym_gain_pct") for r in rs]
        gv = [x for x in g if x is not None]
        gt = f"{np.mean(gv):+.1f}% ± {np.std(gv):.1f}" if gv else "—"
        tdisp = (f"{np.mean(tp):.5f} → {np.mean(ts):.5f}"
                 if all(x is not None for x in tp + ts) else "—")
        L.append(f"| {c} | {tdisp} | {gain(tp, ts)} | {ms(ds)} | {ms(dis)} | {gt} |")
    L.append("")

    # ---------- Table 3 — C5 ----------
    rs = bycase.get("C5_darcy_source", [])
    if rs:
        sp = [r["sym_residual_plain"] for r in rs]
        ss = [r["sym_residual_struct"] for r in rs]
        mp = [r["plain_student_mse"] for r in rs]
        mst = [r["struct_student_mse"] for r in rs]
        g = [r["distill_sym_gain_pct"] for r in rs]
        mse_gain = [100 * (1 - s / p) for p, s in zip(mp, mst)]
        comp = [r["compression_ratio"] for r in rs if r.get("compression_ratio")]
        L += ["## Table 3 — C5 non-manufactured Darcy (5 seeds)", "",
              f"- rotational residual: {min(sp):.3f}–{max(sp):.3f} → "
              f"{np.mean(ss):.4f} (zero in {sum(s == 0 for s in ss)}/{len(ss)} seeds)",
              f"- held-out MSE: {min(mp):.4f}–{max(mp):.4f} → "
              f"{min(mst):.4f}–{max(mst):.4f}",
              f"- MSE gain: {np.mean(mse_gain):+.1f}% ± {np.std(mse_gain):.1f} "
              f"({sum(x > 0 for x in mse_gain)}/{len(mse_gain)} improved)",
              f"- distillation gain: {np.mean(g):+.1f}% "
              f"({sum(x < 0 for x in g)}/{len(g)} negative)",
              f"- compression: {np.mean(comp):.1f}×", ""]

    # ---------- Table 2 — W-RM vs S-RM ----------
    wrm = data["wrm"]
    if wrm:
        L += ["## Table 2 — W-RM (K4) vs S-RM, 3 seeds", "",
              "| Case | plain sym | W-RM sym | S-RM sym | plain MSE | W-RM MSE | S-RM MSE | W-RM worse in sym? |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
        for c in ["C1_burgers", "C2_poisson_disk", "C3_wave", "C4_darcy_sem"]:
            w = [r for r in wrm if r["case"] == c and r["mode"] == "K4"]
            m = bycase.get(c, [])[:3]
            if not w or not m:
                continue
            ws = [r["sym_residual"] for r in w]
            wm = [r["heldout_mse"] for r in w]
            ps = [r["sym_residual_plain"] for r in m]
            ss = [r["sym_residual_struct"] for r in m]
            pm = [r["plain_student_mse"] for r in m]
            sm = [r["struct_student_mse"] for r in m]
            L.append(f"| {c} | {np.mean(ps):.4f} | {np.mean(ws):.4f} | **{np.mean(ss):.4f}** | "
                     f"{np.mean(pm):.5f} | {np.mean(wm):.5f} | {np.mean(sm):.5f} | "
                     f"{'yes' if np.mean(ws) > np.mean(ss) else 'no'} |")
        L.append("")

    # ---------- Table 4 — representation ----------
    rep = data["rep"]
    if rep:
        rows = rep["records"]
        L += ["## Table 4 — representation mechanism (3 seeds)", "",
              "| Case | spectral purity | weight antipodal density |", "|---|---:|---:|"]
        for c in ["C1_burgers", "C3_wave", "C5_darcy_source", "C2_poisson_disk"]:
            v = [r for r in rows if r["case"] == c]
            if not v:
                continue
            L.append(f"| {c} | {np.mean([r['spectral_purity_student'] for r in v]):.3f} | "
                     f"{np.mean([r['weight_antipodal_density'] for r in v]):.2f} |")
        L.append("")

    # ---------- SI Table 4 — resolution ----------
    mesh = data["mesh"]
    if mesh:
        L += ["## SI Table 4 — resolution study (3 seeds)", "",
              "| N | sym plain | sym struct | MSE plain | MSE struct | distill gain |",
              "|---:|---:|---:|---:|---:|---:|"]
        for p in mesh["pipeline"]:
            st = p["stats"]
            def f(k):
                s = st.get(k)
                return f"{s['mean']:.4f} ± {s['std']:.4f}" if s else "—"
            L.append(f"| {p['N']} | {f('sym_residual_plain')} | {f('sym_residual_struct')} | "
                     f"{f('plain_student_mse')} | {f('struct_student_mse')} | "
                     f"{f('distill_sym_gain_pct')} |")
        L.append("")

    # ---------- SI Table 5 — noise ----------
    noise = data["noise"]
    if noise:
        L += ["## SI Table 5 — label noise on C4", "",
              "| noise | sym plain | sym struct | zero sym runs | MSE plain | MSE struct | MSE gain |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
        for level in (0.01, 0.05):
            v = [r for r in noise if r["noise_level"] == level]
            if not v:
                continue
            sp = [r["sym_residual_plain"] for r in v]
            ss = [r["sym_residual_struct"] for r in v]
            mp = [r["plain_student_mse"] for r in v]
            mst = [r["struct_student_mse"] for r in v]
            L.append(f"| {level:.0%} | {np.mean(sp):.4f} | {np.mean(ss):.4f} | "
                     f"{sum(s == 0 for s in ss)}/{len(ss)} | "
                     f"{np.mean(mp):.5f} | {np.mean(mst):.5f} | {gain(mp, mst)} |")
        L.append("")

    txt = "\n".join(L)
    path = os.path.join(OUT, "summary_pinn.md")
    with open(path, "w") as f:
        f.write(txt + "\n")
    print(txt)
    print("\n->", path)


if __name__ == "__main__":
    main()
