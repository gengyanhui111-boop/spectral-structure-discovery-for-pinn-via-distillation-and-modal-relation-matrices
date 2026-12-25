# EXP-0011 formal teacher-free run report

Date: 2026-12-25

## Outcome

The formal teacher-free main experiment completed successfully:

- 5 cases x 5 seeds = 25 records
- 0 errors
- 4 W-RM modes per record: OFFICIAL, K2, K4 and K8
- 100 case-seed-mode W-RM reconstructions in total
- no PINN teacher was instantiated
- no distillation was performed
- formal QC: PASS
- total recorded per-case wall time: 57.75 seconds

The formal JSON is `teacher_free_main.json`. Re-running the driver skipped all
25 completed case-seed pairs, confirming safe resume behaviour.

## Frozen protocol

- Direct front end: width 20, 250 epochs on true training labels
- Plain student: width 20, 300 epochs on true training labels
- S-RM student: width 20, 300 epochs, hard parity or rotational constraint
- W-RM: same direct front end and width-20 reconstruction, no hard symmetry
- Symmetry residual: closed 513-point grid for 1D; exact rotation orbit for 2D
- The old teacher/student compression ratio is not reported

## Main results

Gains below are ratio-of-means on the corrected metric.

| Case | sym-res plain to S-RM | sym gain | held-out MSE plain to S-RM | MSE gain | MSE direction (+/-) |
|---|---:|---:|---:|---:|---:|
| C1 | 0.04772 to 8.632e-09 | 100.000% | 0.00293 to 0.00288 | +1.487% | 1/4 |
| C2 | 0.66457 to 2.818e-07 | 100.000% | 0.04750 to 0.00336 | +92.934% | 5/0 |
| C3 | 0.09864 to 1.295e-08 | 100.000% | 0.00825 to 0.00062 | +92.459% | 5/0 |
| C4 | 0.13999 to 0 | 100.000% | 0.00132 to 0.00022 | +83.714% | 5/0 |
| C5 | 0.45305 to 0 | 100.000% | 0.01205 to 0.00964 | +19.966% | 4/1 |

The old C1/C3 symmetry-residual reductions of 86--89% were measurement-limited
by the defective grid. On the corrected grid, hard architectural constraints
meet symmetry to numerical precision in all five cases.

## W-RM K4 comparison

| Case | sym plain | sym W-RM K4 | sym S-RM | MSE plain | MSE W-RM K4 | MSE S-RM |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0.04772 | 0.04547 | 8.632e-09 | 0.00293 | 0.00296 | 0.00288 |
| C2 | 0.66457 | 0.95777 | 2.818e-07 | 0.04750 | 0.08006 | 0.00336 |
| C3 | 0.09864 | 0.08667 | 1.295e-08 | 0.00825 | 0.02311 | 0.00062 |
| C4 | 0.13999 | 0.09762 | 0 | 0.00132 | 0.00202 | 0.00022 |
| C5 | 0.45305 | 0.49144 | 0 | 0.01205 | 0.01157 | 0.00964 |

W-RM does not induce the target symmetry in any case. K4 also worsens held-out
MSE relative to plain in C2--C4 and is not competitive with S-RM.

## Representation metrics

| Case | spectral purity | weight antipodal density | support ARI |
|---|---:|---:|---:|
| C1 | 0.99495 | 0.44969 | 1.00000 |
| C2 | 0.58417 | 0.41579 | n/a |
| C3 | 0.99508 | 0.45998 | 1.00000 |
| C4 | 0.99739 | 0.49951 | n/a |
| C5 | 0.95861 | 0.41719 | n/a |

## Files produced

- `teacher_free_main.json`: raw formal records
- `summary_teacher_free.json`: full aggregated metrics and QC
- `summary_teacher_free.md`: readable summary tables
- `formal_run.out.log`: complete run progression
- `formal_run.err.log`: empty on successful completion

## Interpretation limits

1. These values must not be pooled numerically with old C1/C3 values measured on
   the defective half-open grid.
2. EXP-0011 establishes the teacher-free main results. It does not recalculate
   the old teacher+distillation SI controls because those models were not
   archived.
3. Absence of a teacher means there is no teacher/student parameter ratio in
   the main comparison. Raw parameter counts and W-RM tied parameter counts are
   reported instead.
4. The formal five-seed results are descriptive. C1 and C5 held-out MSE gains
   remain direction-inconsistent across seeds.

## Manuscript implications

- Replace the main C1--C5 numbers with EXP-0011 values.
- Replace the main W-RM baseline with the teacher-free W-RM results.
- Recompute Figure 2 and Table 4 from the directly supervised front-end
  representation metrics.
- Remove the 86--89% C1/C3 symmetry improvement and 9--20x compression claims.
- Rewrite Figure 1 and Methods so the direct front end is the main method.
- Treat the old teacher+distillation material as non-main evidence. Any residual
  claim from that material must be re-run under the corrected symmetry metric
  before it enters the manuscript or SI.
