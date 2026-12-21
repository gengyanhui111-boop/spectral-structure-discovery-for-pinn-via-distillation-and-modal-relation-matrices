"""Derive control table and bootstrap CIs from EXP-0010 raw records."""
import json
import os
from datetime import datetime

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))
EXP9 = os.path.join(ROOT, "experiment", "EXP-0009_pinn_teacher", "full_results_pinn.json")
RAW = os.path.join(OUT, "raw_controls_stats.json")
SUMMARY = os.path.join(OUT, "summary_controls_stats.md")
BOOT_N = 10000
BOOT_SEED = 20261221

CASE_LABEL = {"C1": "C1 Burgers (parity)", "C4": "C4 real SEM Darcy (rot2)"}
EXP9_CASE = {"C1": "C1_burgers", "C4": "C4_darcy_sem"}


def load(path):
    with open(path) as f:
        return json.load(f)


def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def pct(x, nd=1):
    return "—" if x is None else f"{x:+.{nd}f}%"


def gain(plain, other):
    if plain is None or other is None or not np.isfinite(plain) or not np.isfinite(other):
        return None
    if abs(plain) < 1e-15:
        return 0.0 if abs(other) < 1e-15 else None
    return 100.0 * (1.0 - other / plain)


def boot_ci(vals, n=BOOT_N, seed=BOOT_SEED):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def main():
    records = [r for r in load(RAW) if "error" not in r]
    exp9 = [r for r in load(EXP9) if "error" not in r]

    L = ["# EXP-0010 — controls and 10-seed bootstrap statistics", "",
         f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
         f"Records: {len(records)} (expected 20: C1 and C4 × seeds 0–9).",
         f"Bootstrap: {BOOT_N} paired resamples, fixed seed {BOOT_SEED}, percentile 95% CI.", ""]

    # QC against EXP-0009 seed 0.
    L += ["## QC — seed-0 agreement with EXP-0009", "",
          "| Case | plain sym (EXP9 → EXP10) | structured sym (EXP9 → EXP10) | plain MSE (EXP9 → EXP10) | structured MSE (EXP9 → EXP10) |",
          "|---|---:|---:|---:|---:|"]
    qc_ok = True
    for c in ("C1", "C4"):
        r9 = next(r for r in exp9 if r["case"] == EXP9_CASE[c] and r["seed"] == 0)
        r10 = next((r for r in records if r["case"] == c and r["seed"] == 0), None)
        if r10 is None:
            L.append(f"| {c} | missing EXP-0010 record | — | — | — |")
            qc_ok = False
            continue
        pairs = [
            (r9["sym_residual_plain"], r10["plain_sym_residual"]),
            (r9["sym_residual_struct"], r10["distilled_spectral_sym_residual"]),
            (r9["plain_student_mse"], r10["plain_mse"]),
            (r9["struct_student_mse"], r10["distilled_spectral_mse"]),
        ]
        # EXP-0009 archived symmetry residuals at 5 decimals and MSEs at 8;
        # a 1e-5 tolerance therefore tests exact agreement after archival rounding.
        ok = all(abs(a - b) <= 1e-5 for a, b in pairs)
        qc_ok &= ok
        L.append(f"| {c} | {pairs[0][0]:.5f} → {pairs[0][1]:.5f} | "
                 f"{pairs[1][0]:.5f} → {pairs[1][1]:.5f} | "
                 f"{pairs[2][0]:.5f} → {pairs[2][1]:.5f} | "
                 f"{pairs[3][0]:.5f} → {pairs[3][1]:.5f} | {'' if ok else ' MISMATCH'} |")
    L += ["", f"Seed-0 QC after EXP-0009 archival rounding (sym-res 5 d.p.; MSE 8 d.p.): "
              f"{'PASS' if qc_ok else 'FAIL'}.", ""]

    # Control table.
    L += ["## Controls (10 seeds)", "",
          "| Case | plain sym | distilled-spectral sym | direct-no-distill sym | oracle-hard sym | distilled MSE | direct MSE | oracle MSE | support ARI dist / direct |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in ("C1", "C4"):
        rs = sorted([r for r in records if r["case"] == c], key=lambda r: r["seed"])
        vals = lambda k: [r.get(k) for r in rs]
        ari = (f"{fmt(mean(vals('support_ari_distilled')), 3)} / "
               f"{fmt(mean(vals('support_ari_direct')), 3)}" if c == "C1" else "n/a")
        L.append(f"| {CASE_LABEL[c]} | {fmt(mean(vals('plain_sym_residual')))} | "
                 f"{fmt(mean(vals('distilled_spectral_sym_residual')))} | "
                 f"{fmt(mean(vals('direct_no_distill_sym_residual')))} | "
                 f"{fmt(mean(vals('oracle_hard_sym_residual')))} | "
                 f"{fmt(mean(vals('distilled_spectral_mse')), 5)} | "
                 f"{fmt(mean(vals('direct_no_distill_mse')), 5)} | "
                 f"{fmt(mean(vals('oracle_hard_mse')), 5)} | {ari} |")
    L.append("")

    # Bootstrap table for core gains.
    L += ["## Bootstrap intervals", "",
          "| Case | Metric | Ratio of means | Mean per-seed gain | 95% CI | Direction (n=10) |",
          "|---|---|---:|---:|---:|---|"]
    for c in ("C1", "C4"):
        rs = sorted([r for r in records if r["case"] == c], key=lambda r: r["seed"])
        specs = [
            ("Symmetry residual reduction", "plain_sym_residual",
             "distilled_spectral_sym_residual"),
            ("Held-out MSE improvement", "plain_mse", "distilled_spectral_mse"),
            ("Front-end distill gain", "front_sym_residual_direct",
             "front_sym_residual_distilled"),
            ("Direct minus distilled deployed sym", "distilled_spectral_sym_residual",
             "direct_no_distill_sym_residual"),
        ]
        for name, akey, bkey in specs:
            a = [r.get(akey) for r in rs]
            b = [r.get(bkey) for r in rs]
            per = [gain(x, y) for x, y in zip(a, b)]
            per = [x for x in per if x is not None]
            lo, hi = boot_ci(per)
            rom = gain(mean(a), mean(b))
            pos = sum(x > 0 for x in per)
            neg = sum(x < 0 for x in per)
            zero = sum(x == 0 for x in per)
            L.append(f"| {CASE_LABEL[c]} | {name} | {pct(rom)} | {pct(mean(per))} | "
                     f"[{pct(lo)}, {pct(hi)}] | +{pos} / −{neg} / 0:{zero} |")
    L.append("")

    # Interpretation aids.
    L += ["## Reading notes", "",
          "- `oracle-hard` uses the known PDE symmetry family and is an upper-bound control, not a discovered structure.",
          "- `direct-no-distill` keeps the same deployed width and fine-tuning budget but removes the teacher; for C1 its spectral support is extracted from the directly supervised front-end student, for C4 the rotational family is fixed by the case.",
          "- Negative front-end distill gains mean that PINN-teacher distillation increased the symmetry residual relative to equal-budget direct supervision.",
          "- Percentile CIs describe the ten-seed sample; they are not a significance test against a pre-registered effect size.", ""]

    with open(SUMMARY, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\n->", SUMMARY)


if __name__ == "__main__":
    main()
