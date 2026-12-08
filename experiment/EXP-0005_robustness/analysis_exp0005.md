# EXP-0005 analysis

## A. Main table: 5 seeds

records=20 (expected 20); cases=['C1_burgers', 'C2_poisson_disk', 'C3_wave', 'C4_darcy_sem']; seeds=[0, 1, 2, 3, 4]

| Case | sym plain | sym struct | MSE plain | MSE struct | transfer plain | transfer struct | sym struct<plain (n/5) | MSE struct≤plain (n/5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_burgers | 0.0455±0.0111 | 0.0063±0.0000 | 0.0029±0.0002 | 0.0029±0.0002 | 0.0118±0.0009 | 0.0120±0.0009 | 5/5 | 1/5 |
| C2_poisson_disk | 0.6646±0.5778 | 0.0000±0.0000 | 0.0475±0.0337 | 0.0034±0.0006 | 0.0942±0.0324 | 0.1493±0.0019 | 5/5 | 5/5 |
| C3_wave | 0.1021±0.0498 | 0.0113±0.0003 | 0.0082±0.0017 | 0.0006±0.0005 | 0.6392±0.0239 | 0.6821±0.0063 | 5/5 | 5/5 |
| C4_darcy_sem | 0.1400±0.0853 | 0.0000±0.0000 | 0.0013±0.0003 | 0.0002±0.0001 | 0.0292±0.0009 | 0.0280±0.0011 | 5/5 | 5/5 |

### Direction consistency: new seeds 3/4 vs original 0/1/2

- C1_burgers: sym gain old=+85.4% new=+87.1% [OK]; MSE gain old=-4.4% new=+9.9%
- C2_poisson_disk: sym gain old=+100.0% new=+100.0% [OK]; MSE gain old=+93.3% new=+92.3%
- C3_wave: sym gain old=+88.3% new=+89.7% [OK]; MSE gain old=+94.2% new=+89.3%
- C4_darcy_sem: sym gain old=+100.0% new=+100.0% [OK]; MSE gain old=+81.0% new=+87.7%

## B. C4 label-noise robustness

Clean baseline = C4 seeds 0/1/2 from the main table. Noise applied to TRAINING labels only.

| noise | seed | sym plain | sym struct | held-out MSE plain | held-out MSE struct | transfer plain | transfer struct |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 0.12413 | 0.00000 | 0.001672 | 0.000378 | 0.028995 | 0.029890 |
| 0% | 1 | 0.06674 | 0.00000 | 0.000892 | 0.000190 | 0.028025 | 0.026915 |
| 0% | 2 | 0.12017 | 0.00000 | 0.001370 | 0.000179 | 0.028962 | 0.027753 |
| 1% | 0 | 0.12094 | 0.00000 | 0.001605 | 0.000306 | 0.028300 | 0.029229 |
| 1% | 1 | 0.06523 | 0.00000 | 0.000855 | 0.000156 | 0.027475 | 0.026364 |
| 1% | 2 | 0.11423 | 0.00000 | 0.001386 | 0.000154 | 0.028576 | 0.027306 |
| 5% | 0 | 0.11614 | 0.00000 | 0.001680 | 0.000371 | 0.025783 | 0.026862 |
| 5% | 1 | 0.06386 | 0.00000 | 0.000899 | 0.000348 | 0.025346 | 0.024457 |
| 5% | 2 | 0.09065 | 0.00000 | 0.001597 | 0.000312 | 0.027150 | 0.025777 |

### Frozen decision rules

- 1%: rule1 sym struct<plain 3/3 -> PASS; rule2 MSE struct≤plain×1.10 3/3 -> PASS; mean sym gain=+100.0%, mean MSE gain=+84.0%
- 5%: rule1 sym struct<plain 3/3 -> PASS; rule2 MSE struct≤plain×1.10 3/3 -> PASS; mean sym gain=+100.0%, mean MSE gain=+75.3%
