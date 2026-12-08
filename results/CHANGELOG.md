# Results changelog

## 2026-12-05 — v2 full-pipeline rebuild

**Critical correction to v1 (EXP-0001):** The reported `ari_spectral = 1.000` in
`experiment/results/exp0001_results.json` is **not scientifically valid**. Diagnosis:

- v1 clustered 256 FFT modes (including conjugate negative frequencies), 256 grid
  nodes, and 256 weight entries — all three happened to have length 256, so ARI
  could be computed across them. This length coincidence is an artifact, not a
  valid comparison.
- The parity label `|imag(c)| > |real(c)|` is degenerate for an exactly odd
  solution: all modes fall in one class. Diagnostic showed label distribution
  `[0, 127]` and ARI = 0.0 when computed on a strictly defined parity label.
- With conjugate symmetry of a real signal, `|imag| > |real|` produces a
  alternating sign pattern that superficially matched the clustering, inflating ARI.

**Decision:** discard v1 ARI-based discoverability claim. v1 remains as
`exp0001_results.json` for audit only. New metrics in v2:

1. `support_ari` — modal support recovery, both sides are modal sets (same object,
   valid ARI);
2. `symmetry_residual` — functional constraint satisfaction of the reconstructed
   student, plain vs structure-constrained (same function object);
3. `sparsity_ratio` — spectral modes vs nodes for 99% energy;
4. `compression_ratio`, `student_mse`, `transfer_mse`.

All structural labels used for scoring only; no leakage into training.

### Run-2 fixes (same day)
- C2 crashed: `label_bin[sel]` indexed position values into a 64-length array;
  corrected to `label_bin.ravel()[sel]` (select modal positions, not label values).
- C3 teacher underfit (MSE ~0.26 on sin(3*pi*x) standing wave): raised teacher
  width 64->96 and epochs 500->1200 for C3 only. Both methods share the same
  teacher, so fairness is preserved.
- No other metric definitions changed between run-1 and run-2.

### Run-3 (same day) — real SEM case + distillation ablation

**C4 replaced with a real SEM solution.** The v2 `darcy_1d` case synthesized its
target from a prescribed Fourier mode set (`active = [1,2,4,5]`), which is not a
PDE solve and was the most vulnerable point to reviewer criticism. C4 is now
`darcy_sem`: the author's verified 2D spectral-element Darcy solver
(`darcy-sem-penalty` / `darcy_sem/src/solver.py`, GLL basis, saddle-point
velocity-pressure solve) is run on [0,1]^2 with manufactured solution
`p = cos(pi x) cos(pi y) e^{-t}`. The **discrete numerical pressure** is the
regression target (N=7, dt=0.1; L2 pressure error ~3e-5). The element count
originally written here ("2x2 elements, 64 pressure nodes") was wrong — see
Run-4 correction below: one element, 49 pressure nodes. The
structure is the exact 180-degree rotational symmetry about the domain center,
re-expressed as m=2 rotation about the origin after the shift X=2x-1, Y=2y-1.
Train/held-out split is a 60/40 random partition of the 49 GLL pressure nodes;
transfer uses the same solver at t=0.8 (same structure, decayed amplitude).
Solver source copied to `method/sem/` with attribution in the module header.

**Distillation ablation — first design discarded, then corrected.** The initial
ablation compared the teacher (width 64, true labels, 500 epochs) against the
distilled student (width 32, soft labels, 250 epochs). This is confounded by
capacity and training budget: the huge negative gains (e.g. C3 −797%) cannot
be attributed to distillation. Corrected design adds `s_direct`, a student of
the SAME width (32) trained for the SAME 250 epochs directly on true labels.
New fields: `direct_support_ari`, `direct_sym_residual`,
`distilled_sym_residual`, `teacher_sym_residual` (reference only), and
`distill_sym_gain_pct = 100*(1 - distilled_sym/direct_sym)`. Only the fair
direct-vs-distilled comparison is reported in the paper.

### Run-4 (2026-12-06) — C4 SEM resolution study + description correction

**Correction to the v3 description of C4.** The copied solver assembles a
**single spectral element** on [0,1]^2; the `n_elem` argument of
`darcy_sem()` is kept for API compatibility but is not used by the solver.
The main C4 configuration (`n=8`) therefore has solver polynomial degree
N=7, **7×7=49 GLL pressure nodes (29 train / 20 held-out)**, not "2×2
elements / 64 pressure nodes" as written in v3's Section 3.1 and in the
Run-3 changelog. No numerical result changes — this is a documentation fix
only; the main JSON reports `node_count = 29` for every C4 seed, consistent
with 49 nodes at 60% training split.

**New study.** `scripts/run_mesh_convergence.py` reruns the solver and the full
pipeline at N∈{5,7,9,11} (25/49/81/121 pressure DOF), three seeds each, with
all budgets unchanged. Outputs: `results/raw/mesh_convergence.json`,
`results/mesh_convergence.md`; `scripts/analyze.py` now appends the convergence
table to `results/summary.md`. Key findings:

- Pressure L2 error 2.047e-3 → 1.500e-9 (≈1.4×10⁶ reduction); velocity L2
  plateaus at ≈3.2e-4 for N≥7 (implicit-Euler error at dt=0.1, pressure is
  the only regression target).
- Discrete rot2 residual of the numerical pressure is ≈1e-15 at every N.
- Structured student: zero rotational residual and lower held-out MSE than the
  plain student at **every** resolution. Plain-student residual decreases with
  N (0.213→0.082) because denser sampling eases learning — expected, not a
  confound.
- Mean distillation gain is negative at all four N (−62.6%, −113.2%, −23.4%,
  −28.5%) but has high variance and mixed per-seed signs; the case-dependent
  wording in Sections 4.3/4.5 of `paper/manuscript_v4.md` is therefore kept.

N=7 reproduces the main C4 numbers exactly (sym 0.1037±0.0262, gain
−113.2±127.8), confirming the pipeline level mapping (`cases.darcy_sem(n)`
uses solver degree N=n−1). An earlier run with the wrong mapping
(`n=N` instead of `n=N+1`) was discarded before reporting.

### Editorial preparation (2026-12-06, same day)

- **[16] bibliography corrected and completed** after checking the source PDF
  (`/Users/gyh/WorkBuddy/darcy-sem-penalty/references/s13661-025-02204-6.pdf`,
  first-page header). v4 previously gave the wrong title and initials:
  Chorfi N., Abdelwahed M., Ouertani H., "The Penalty resolution of the
  spectral element discretization of the time dependent Darcy equations",
  *Boundary Value Problems* 2025, Article no. 192,
  DOI 10.1186/s13661-025-02204-6. Section 3.1 wording changed from
  "author's previously verified implementation [16]" to a neutral statement
  about following the GLL formulation of [16] while solving the coupled
  system directly — this also avoids de-anonymizing a double-blind submission.
- **Anonymous submission file created**: `paper/manuscript_v4_submission.md`
  = v4 minus the Author note, draft/date line, internal file paths
  (`results/...`, `literature_review_30.md`) and the discarded-ablation note.
  No numerical or textual claim in the paper body changed.
- **Cover letter drafted**: `paper/cover_letter_CMAME.md`, addressed to CMAME,
  with placeholders for corresponding-author details and explicit statements
  on originality, no concurrent submission, no competing interests and
  anonymized manuscript. For JCP, only the journal/editor line needs changing.
- No manuscript or letter has been submitted or emailed. External submission
  still requires the user's explicit go-ahead.

### Figure set v1 (2026-12-06, same day)

- Added three data figures to both `paper/manuscript_v4.md` and the anonymous
  submission file: Fig. 1 paired structure-constraint effect (4 cases × 3 seeds),
  Fig. 2 fair distillation ablation (paired symmetry residuals and gains),
  Fig. 3 SEM resolution study (solver convergence + student metrics across N).
  Tables remain the primary numerical record; no figure adds a statistic that
  is absent from the source JSON files.
- Source tables, plotting code, captions and exported PDF/SVG/PNG live under
  `Figure/Data/FIG-0001…0003/`; `Figure/project-style.json` fixes group colors.
  QA records note that PyMuPDF was unavailable, so export binding was completed
  with pypdf + `sips` rendering and direct inspection of every figure.
- First visual pass found the Fig. 2 legend covering C1 points; it was moved
  from lower-left to upper-left and all figures were re-inspected in PNG and
  PDF render. Final `source_binding.py` check: `recorded_files_match` for all
  three figures.
