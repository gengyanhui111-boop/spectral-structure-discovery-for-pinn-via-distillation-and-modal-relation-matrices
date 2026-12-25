# EXP-0011 teacher-free summary

- Records: 25
- QC: PASS
- Teacher: none
- Distillation: false
- Symmetry residual: closed 513-point grid including endpoints
- Main comparison: width-20 direct front end, plain width-20 student and hard-constrained width-20 student
- W-RM: same direct front end, no hard symmetry; four clustering modes
- The old teacher/student compression ratio is not reported.

## Main results

Gains are ratio-of-means unless otherwise noted. Direction counts use per-seed gains.

| Case | sym-res plain → S-RM | sym gain | MSE plain → S-RM | MSE gain | MSE direction +/−/0 | transfer gain |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0.04772 → 8.632e-09 | 100.000% | 0.00293 → 0.00288 | 1.487% | 1/4/0 | -1.317% |
| C2 | 0.66457 → 2.818e-07 | 100.000% | 0.04750 → 0.00336 | 92.934% | 5/0/0 | -58.488% |
| C3 | 0.09864 → 1.295e-08 | 100.000% | 0.00825 → 0.00062 | 92.459% | 5/0/0 | -6.708% |
| C4 | 0.13999 → 0 | 100.000% | 0.00132 → 0.00022 | 83.714% | 5/0/0 | 4.002% |
| C5 | 0.45305 → 0 | 100.000% | 0.01205 → 0.00964 | 19.966% | 4/1/0 | -36.692% |

## W-RM K4 comparison

| Case | sym plain | sym W-RM K4 | sym S-RM | MSE plain | MSE W-RM K4 | MSE S-RM |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0.04772 | 0.04547 | 8.632e-09 | 0.00293 | 0.00296 | 0.00288 |
| C2 | 0.66457 | 0.95777 | 2.818e-07 | 0.04750 | 0.08006 | 0.00336 |
| C3 | 0.09864 | 0.08667 | 1.295e-08 | 0.00825 | 0.02311 | 0.00062 |
| C4 | 0.13999 | 0.09762 | 0 | 0.00132 | 0.00202 | 0.00022 |
| C5 | 0.45305 | 0.49144 | 0 | 0.01205 | 0.01157 | 0.00964 |

## Representation mechanism

| Case | spectral purity | weight antipodal density | support ARI |
|---|---:|---:|---:|
| C1 | 0.99495 | 0.44969 | 1.00000 |
| C2 | 0.58417 | 0.41579 | n/a |
| C3 | 0.99508 | 0.45998 | 1.00000 |
| C4 | 0.99739 | 0.49951 | n/a |
| C5 | 0.95861 | 0.41719 | n/a |

## Parameters

| Case | front end | plain | S-RM | W-RM K4 |
|---|---:|---:|---:|---:|
| C1 | 481.0 | 481.0 | 481.0 | 161.0 |
| C2 | 501.0 | 501.0 | 501.0 | 181.0 |
| C3 | 481.0 | 481.0 | 481.0 | 161.0 |
| C4 | 501.0 | 501.0 | 501.0 | 181.0 |
| C5 | 501.0 | 501.0 | 501.0 | 181.0 |

## QC

- `expected_25_successful_records`: PASS
- `no_errors`: PASS
- `exact_case_seed_set`: PASS
- `no_teacher_mode`: PASS
- `no_distillation`: PASS
- `all_four_wrm_modes`: PASS
- `hard_srm_residual_below_1e-4`: PASS
- `all_required_metrics_finite`: PASS

These values are new teacher-free estimates on the corrected grid. They must not be pooled numerically with old C1/C3 residuals measured on the defective half-open grid.
