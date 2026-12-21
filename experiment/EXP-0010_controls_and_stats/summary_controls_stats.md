# EXP-0010 — controls and 10-seed bootstrap statistics

Generated: 2026-12-21T21:40:16+08:00
Records: 20 (expected 20: C1 and C4 × seeds 0–9).
Bootstrap: 10000 paired resamples, fixed seed 20261221, percentile 95% CI.

## QC — seed-0 agreement with EXP-0009

| Case | plain sym (EXP9 → EXP10) | structured sym (EXP9 → EXP10) | plain MSE (EXP9 → EXP10) | structured MSE (EXP9 → EXP10) |
|---|---:|---:|---:|---:|
| C1 | 0.02471 → 0.02471 | 0.00633 → 0.00633 | 0.00293 → 0.00293 | 0.00314 → 0.00314 |  |
| C4 | 0.12413 → 0.12413 | 0.00000 → 0.00000 | 0.00167 → 0.00167 | 0.00038 → 0.00038 |  |

Seed-0 QC after EXP-0009 archival rounding (sym-res 5 d.p.; MSE 8 d.p.): PASS.

## Controls (10 seeds)

| Case | plain sym | distilled-spectral sym | direct-no-distill sym | oracle-hard sym | distilled MSE | direct MSE | oracle MSE | support ARI dist / direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 Burgers (parity) | 0.0557 | 0.0063 | 0.0063 | 0.0063 | 0.00302 | 0.00316 | 0.00314 | 1.000 / 0.949 |
| C4 real SEM Darcy (rot2) | 0.1193 | 0.0000 | 0.0000 | 0.0000 | 0.00029 | 0.00021 | 0.00025 | n/a |

## Bootstrap intervals

| Case | Metric | Ratio of means | Mean per-seed gain | 95% CI | Direction (n=10) |
|---|---|---:|---:|---:|---|
| C1 Burgers (parity) | Symmetry residual reduction | +88.6% | +87.0% | [+83.6%, +89.7%] | +10 / −0 / 0:0 |
| C1 Burgers (parity) | Held-out MSE improvement | +3.8% | +2.6% | [-2.8%, +8.6%] | +4 / −6 / 0:0 |
| C1 Burgers (parity) | Front-end distill gain | -52.1% | -46.2% | [-77.0%, -17.9%] | +2 / −8 / 0:0 |
| C1 Burgers (parity) | Direct minus distilled deployed sym | -0.1% | -0.1% | [-0.6%, +0.5%] | +5 / −5 / 0:0 |
| C4 real SEM Darcy (rot2) | Symmetry residual reduction | +100.0% | +100.0% | [+100.0%, +100.0%] | +10 / −0 / 0:0 |
| C4 real SEM Darcy (rot2) | Held-out MSE improvement | +77.3% | +70.0% | [+54.8%, +82.2%] | +10 / −0 / 0:0 |
| C4 real SEM Darcy (rot2) | Front-end distill gain | -109.6% | -161.8% | [-247.6%, -75.7%] | +1 / −9 / 0:0 |
| C4 real SEM Darcy (rot2) | Direct minus distilled deployed sym | +0.0% | +0.0% | [+0.0%, +0.0%] | +0 / −0 / 0:10 |

## Reading notes

- `oracle-hard` uses the known PDE symmetry family and is an upper-bound control, not a discovered structure.
- `direct-no-distill` keeps the same deployed width and fine-tuning budget but removes the teacher; for C1 its spectral support is extracted from the directly supervised front-end student, for C4 the rotational family is fixed by the case.
- Negative front-end distill gains mean that PINN-teacher distillation increased the symmetry residual relative to equal-budget direct supervision.
- Percentile CIs describe the ten-seed sample; they are not a significance test against a pre-registered effect size.

