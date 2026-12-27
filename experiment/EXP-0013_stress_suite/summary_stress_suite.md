# EXP-0013 stress-suite results

Independent unit: training seed (n=5). Intervals are descriptive 95% paired percentile-bootstrap intervals with 10,000 resamples and RNG seed 20261226.

| Case | symmetry plain to hard | symmetry gain [95% CI] | MSE plain to hard | MSE gain [95% CI] | positive MSE seeds |
|---|---:|---:|---:|---:|---:|
| S1_burgers_low_viscosity | 0.0043549 to 8.9331e-09 | +100.0% [100.0, 100.0] | 0.00110195 to 0.00111 | -0.7% [-2.0, 0.4] | 2/5 |
| S2_poisson_m5 | 1.0715 to 5.3826e-07 | +100.0% [100.0, 100.0] | 0.0504824 to 0.0309801 | +38.6% [7.8, 69.6] | 5/5 |
| S3_darcy_sem_N11 | 0.11846 to 0 | +100.0% [100.0, 100.0] | 0.00100662 to 0.000170226 | +83.1% [76.3, 88.7] | 5/5 |
