# EXP-0010 execution report — controls and 10-seed bootstrap statistics

## Status

**Completed after one corrected rerun.** Formal results are in `raw_controls_stats.json` (20/20 case-seed records, no error records). The first attempt is retained as `raw_controls_stats_attempt1.json` and `run_attempt1.log`; it failed QC and was not used.

## Scope and frozen protocol

- Cases: C1 Burgers and C4 real spectral-element Darcy.
- Seeds: 0–9 for each case.
- Teacher: PINN, `PINN_EPOCHS=3000`, `PINN_W_OBS=3.0`, `TEACHER_MODE=pinn`.
- Front end: width-32 distilled student vs equal-width directly supervised student, both 250 epochs.
- Deployed branches: width-20 plain, distilled-spectral (primary S-RM), direct-no-distill, and oracle-hard; all fine-tuned 300 epochs on the same true labels.
- Bootstrap: 10,000 paired resamples of per-seed gains, fixed RNG 20261221, percentile 95% intervals.

## Key observations

| Case | Symmetry reduction (10-seed mean) | 95% CI | Held-out MSE gain | 95% CI | Direction |
|---|---:|---:|---:|---:|---|
| C1 Burgers | +87.0% | [+83.6%, +89.7%] | +2.6% | [−2.8%, +8.6%] | symmetry +10/10; MSE +4/−6 |
| C4 real SEM Darcy | +100.0% | [+100.0%, +100.0%] | +70.0% | [+54.8%, +82.2%] | symmetry +10/10; MSE +10/10 |

Controls:

- C1 distilled-spectral, direct-no-distill and oracle-hard all reach a symmetry residual of about 0.0063; C4 all three reach machine zero.
- C1 support ARI is 1.000 for the distilled front end and 0.949 for the direct front end: direct spectral extraction still recovers the support, but slightly less cleanly.
- Front-end distillation is harmful: C1 mean gain −46.2% (95% CI [−77.0%, −17.9%], 8/10 negative); C4 mean gain −161.8% (95% CI [−247.6%, −75.7%], 9/10 negative).
- The deployed direct-no-distill branch matches the distilled-spectral branch in symmetry (C1 mean gap −0.1%, CI [−0.6%, +0.5%]; C4 identical zeros), supporting the interpretation that the teacher is not the source of the structural gain.

## QC and deviations

- Attempt 1 failed seed-0 agreement because the new script initialized plain and structured students with independent RNG resets, whereas EXP-0009 initializes them consecutively under one `manual_seed(seed+2)`. The mismatch affected only the new control script, not existing manuscript results.
- Correction: restored the EXP-0009 initialization order for the primary plain/structured pair; all other branches keep independent seeds.
- Attempt 2 seed-0 agreement with EXP-0009 passes after archival rounding (EXP-0009 stored symmetry residuals to 5 d.p. and MSE to 8 d.p.). Full precision values and the comparison are in `summary_controls_stats.md`.
- All 20 formal records have finite values for reported metrics; no seed was excluded after observing outcomes.

## Interpretation boundaries

- `oracle-hard` uses the known PDE symmetry family; it is an upper-bound positive control, not evidence of de novo symmetry discovery.
- For C4 the spectral support label is not comparable across radial/angular bases; the direct-no-distill control isolates the teacher but does not claim a 2D spectral support extraction.
- The ten-seed percentile intervals are descriptive uncertainty. They are not a pre-registered significance test, and the C1 held-out MSE interval crosses zero.
- The main text must retain the C1 MSE direction instability (4/10 positive, 6/10 negative).

## Resources

- Attempt 1: 37m 02s wall time, aborted for QC failure, retained but unused.
- Attempt 2: 37m 53s wall time, completed; CPU-only local run.
- Environment fingerprint, code hashes and git status are stored in each JSON record.

## Outputs and reproduction

```bash
cd /Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project
PINN_EPOCHS=3000 PINN_W_OBS=3.0 \
SEEDS=0,1,2,3,4,5,6,7,8,9 ONLY_CASES=C1,C4 \
OUTPUT_JSON=raw_controls_stats.json \
/usr/local/bin/python3.11 experiment/EXP-0010_controls_and_stats/run_controls_and_seeds.py

/usr/local/bin/python3.11 experiment/EXP-0010_controls_and_stats/analyze_controls_stats.py
```

Derived table for manuscript use: `summary_controls_stats.md`.
