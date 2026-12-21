# EXP-0010 execution brief — controls and seed statistics

## Goal

Strengthen the Nature Communications submission by (i) adding positive controls that separate the effect of representation from the effect of distillation, and (ii) expanding the two unstable cases (C1 Burgers, C4 real SEM Darcy) to ten seeds with percentile bootstrap confidence intervals.

## Design source

Minimal execution brief derived directly from the author's request and the adopted V6 manuscript; no separate `Design/` packet exists in this project. The authoritative protocol remains V6 (`paper/manuscript_v6_nc.tex`) and EXP-0009 (`experiment/EXP-0009_pinn_teacher/`).

## Conditions

For each case-seed, all branches share the same PINN teacher, training nodes and held-out nodes:

| Branch | Structure source | Front-end student | Deployed student |
|---|---|---|---|
| `plain` | none | none | width-20 unconstrained |
| `distilled_spectral` (primary S-RM) | distilled student spectral support / known family | width-32 distilled, 250 epochs, PINN soft labels + L2 | width-20 hard constraint, 300 epochs |
| `direct_no_distill` | directly supervised student spectral support (C1) or known rot2 family (C4) | width-32 supervised directly on true labels, 250 epochs | width-20 hard constraint, 300 epochs |
| `oracle_hard` | known PDE symmetry only | none | width-20 hard constraint, 300 epochs |

C1 uses odd parity; C4 uses the 180-degree orbit average. The oracle is an upper-bound positive control, not a new discovery mechanism. The no-distillation branch tests whether the teacher is necessary for the proposed spectral route.

## Seeds and inputs

- Formal run: `SEEDS=0..9`, `ONLY_CASES=C1,C4`.
- `PINN_EPOCHS=3000`, `PINN_W_OBS=3.0`, `TEACHER_MODE=pinn`.
- C4 uses the frozen EXP-0009 case-call protocol (`case_fn()` with its default split seed) so results remain comparable with the main table.
- Smoke run: `PINN_EPOCHS=30`, `SEEDS=0`, separate output file; never pooled with formal results.

## Evaluation

Per seed: functional symmetry residual, held-out MSE, transfer MSE, support ARI (C1 only), direct-vs-distilled extraction residual gain, and branch gaps against the oracle. Bootstrap: 10,000 paired resamples of ten per-seed values, fixed RNG 20261221, percentile 95% intervals; both ratio-of-means and mean-of-per-seed-gains are reported.

## Acceptance and QC

- Teacher configuration and seed must be present in every record.
- No NaN/Inf in numeric metrics; missing values must be `null` with a reason.
- Formal C1/C4 seed-0 metrics must reproduce EXP-0009 seed-0 values within rounding tolerance before aggregation.
- All ten formal case-seed records must exist before the summary is treated as complete.
- Negative or direction-inconsistent gains are retained and reported; no seed is excluded after seeing results.

## Budget

CPU-only local run. Ten seeds per case at the frozen PINN budget; expected wall time is recorded from actual logs. No hyperparameter search is authorized in this batch.

## Outputs

- `raw_controls_stats.json` — raw per-seed records.
- `summary_controls_stats.md` — derived bootstrap summary.
- `execution-report.md` — run status, QC, deviations and interpretation.
