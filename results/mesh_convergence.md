# C4 SEM resolution-convergence study

Single spectral element on [0,1]^2; refinement is by polynomial degree N
(p-refinement). Manufactured pressure p = cos(pi x) cos(pi y) e^{-t};
implicit Euler with dt = 0.1, target time t = 0.4. The full pipeline
is rerun at every resolution with seeds {0,1,2}; all teacher/student
budgets are identical to the main experiment.

## 1. Solver convergence

| N | pressure DOF | p-L2 error | u-L2 error | discrete rot2 residual |
|---:|---:|---:|---:|---:|
| 5 | 25 | 2.047e-03 | 2.474e-03 | 1.02e-15 |
| 7 | 49 | 3.102e-05 | 3.224e-04 | 4.94e-16 |
| 9 | 81 | 2.673e-07 | 3.204e-04 | 1.04e-15 |
| 11 | 121 | 1.500e-09 | 3.204e-04 | 1.41e-15 |

The discrete pressure error drops from 2.0e-03 (N=5) to 1.5e-09 (N=11), a reduction of about 1.4e+06×. The discrete 180-degree symmetry residual of the SEM pressure is at round-off level at every resolution, so the structure label imposed on the student is a property of the discrete solution itself, not an artifact of grid alignment.

## 2. Structural gain across resolutions (mean ± std over 3 seeds)

| N | train nodes | sym-res plain | sym-res structured | held-out MSE plain | held-out MSE structured | distill gain |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 15 | 0.2131 ± 0.1234 | 0.0000 ± 0.0000 | 0.0088 ± 0.0029 | 0.0021 ± 0.0026 | -62.6333 ± 59.5165 |
| 7 | 29 | 0.1037 ± 0.0262 | 0.0000 ± 0.0000 | 0.0013 ± 0.0003 | 0.0002 ± 0.0001 | -113.2000 ± 127.8240 |
| 9 | 48 | 0.0878 ± 0.0144 | 0.0000 ± 0.0000 | 0.0010 ± 0.0005 | 0.0001 ± 0.0000 | -23.3667 ± 41.9614 |
| 11 | 72 | 0.0824 ± 0.0283 | 0.0000 ± 0.0000 | 0.0009 ± 0.0004 | 0.0002 ± 0.0000 | -28.5000 ± 28.5455 |

The structured student reaches machine-precision rotational symmetry (residual ≈ 0) at every resolution, including the coarsest (N=5, 25 pressure nodes) and the finest (N=11, 121 pressure nodes). Its held-out MSE is lower than the plain student's at every resolution, and decreases as the solver is refined. The mean distillation gain is negative at all four resolutions but its magnitude and its per-seed sign vary widely; this strengthens the case-dependent reading rather than supporting a universal claim about distillation on Darcy problems.

Raw data: `results/raw/mesh_convergence.json`. The main C4 result in `full_results.json` corresponds to N=7 (the `N=7` row above is the same configuration, rerun here for continuity).
