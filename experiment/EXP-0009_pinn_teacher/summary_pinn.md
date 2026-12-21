# Route B (PINN teacher) — recomputed manuscript numbers

Main-table records: 25; files present: main, wrm, rep, mesh, noise

## Table 1 — symmetry & accuracy (5 seeds, C1–C4)

| Case | sym-res plain→struct | sym gain | MSE plain→struct | MSE gain (ratio of means) | compression |
|---|---|---|---|---|---|
| C1 | 0.0455 → **0.0063** | +86.1% | 0.0029 → 0.0029 | +1.5% | 9.18× |

C1 per-seed MSE gain (%): -7.4, -4.0, -1.5, -0.6, +18.4; mean of per-seed gains +1.0%.
| C2 | 0.6646 → **0.0000** | +100.0% | 0.0475 → 0.0034 | +92.9% | 8.82× |
| C3 | 0.1021 → **0.0113** | +88.9% | 0.0082 → 0.0006 | +92.5% | 20.16× |
| C4 | 0.1400 → **0.0000** | +100.0% | 0.0013 → 0.0002 | +83.7% | 8.82× |

## SI Tables 1–2 — transfer and distillation ablation (5 seeds)

| Case | transfer plain→struct | transfer gain | direct sym-res | distilled sym-res | distill gain (mean ± std) |
|---|---|---|---|---|---|
| C1_burgers | 0.01184 → 0.01200 | -1.3% | 0.0630 ± 0.0152 | 0.1318 ± 0.0565 | -104.4% ± 76.0 |
| C2_poisson_disk | 0.09418 → 0.14926 | -58.5% | 0.5419 ± 0.2393 | 0.5400 ± 0.2436 | +0.8% ± 2.0 |
| C3_wave | 0.63920 → 0.68208 | -6.7% | 0.1497 ± 0.0655 | 0.1474 ± 0.0584 | -0.1% ± 9.1 |
| C4_darcy_sem | 0.02918 → 0.02801 | +4.0% | 0.0733 ± 0.0282 | 0.1900 ± 0.1264 | -170.5% ± 129.4 |

## Table 3 — C5 non-manufactured Darcy (5 seeds)

- rotational residual: 0.268–0.615 → 0.0000 (zero in 5/5 seeds)
- held-out MSE: 0.0071–0.0209 → 0.0062–0.0145
- MSE gain: +16.7% ± 22.9 (4/5 improved)
- distillation gain: -144.3% (4/5 negative)
- compression: 8.8×

## Table 2 — W-RM (K4) vs S-RM, 3 seeds

| Case | plain sym | W-RM sym | S-RM sym | plain MSE | W-RM MSE | S-RM MSE | W-RM worse in sym? |
|---|---:|---:|---:|---:|---:|---:|---|
| C1_burgers | 0.0434 | 0.0465 | **0.0063** | 0.00288 | 0.00295 | 0.00301 | yes |
| C2_poisson_disk | 0.6489 | 1.2775 | **0.0000** | 0.04874 | 0.08336 | 0.00324 | yes |
| C3_wave | 0.0970 | 0.1171 | **0.0113** | 0.00883 | 0.01003 | 0.00051 | yes |
| C4_darcy_sem | 0.1037 | 0.2050 | **0.0000** | 0.00131 | 0.00165 | 0.00025 | yes |

## Table 4 — representation mechanism (3 seeds)

| Case | spectral purity | weight antipodal density |
|---|---:|---:|
| C1_burgers | 0.995 | 0.38 |
| C3_wave | 0.998 | 0.43 |
| C5_darcy_source | 0.824 | 0.37 |
| C2_poisson_disk | 0.574 | 0.40 |

## SI Table 4 — resolution study (3 seeds)

| N | sym plain | sym struct | MSE plain | MSE struct | distill gain |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.2131 ± 0.1234 | 0.0000 ± 0.0000 | 0.0088 ± 0.0029 | 0.0021 ± 0.0026 | -211.2667 ± 60.8400 |
| 7 | 0.1037 ± 0.0262 | 0.0000 ± 0.0000 | 0.0013 ± 0.0003 | 0.0002 ± 0.0001 | -146.6667 ± 114.0386 |
| 9 | 0.0878 ± 0.0144 | 0.0000 ± 0.0000 | 0.0010 ± 0.0005 | 0.0001 ± 0.0000 | -72.7667 ± 24.5342 |
| 11 | 0.0824 ± 0.0283 | 0.0000 ± 0.0000 | 0.0009 ± 0.0004 | 0.0002 ± 0.0000 | -107.5667 ± 74.1770 |

## SI Table 5 — label noise on C4

| noise | sym plain | sym struct | zero sym runs | MSE plain | MSE struct | MSE gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 0.1001 | 0.0000 | 3/3 | 0.00128 | 0.00021 | +84.0% |
| 5% | 0.0902 | 0.0000 | 3/3 | 0.00139 | 0.00034 | +75.3% |

