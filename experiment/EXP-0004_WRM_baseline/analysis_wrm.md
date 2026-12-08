# EXP-0004 · W-RM baseline results

First real implementation of the Ψ-NN-style weight-relation baseline claimed
in manuscript_v4 §2.1. HAC average + Euclidean on |W| rows of a width-20
distilled student; same-cluster rows tied as one trainable parameter.
No hard symmetry in W-RM (that is the S-RM mechanism).

## Protocol deviations from the original paper

- Original δ=0.1 is calibrated on Ψ-NN's larger/longer-trained network.
  Here it yields 20/20 clusters (no tying) — reported as OFFICIAL, not hidden.
- CALIBRATED modes K2/K4/K8 force a meaningful number of clusters.
- W-RM distilled student width 20 (vs 32 in S-RM) so cluster labels fit
  the reconstructed student; teacher and 250-epoch budget unchanged.
- Full R semantics (sign reversal, permutation) not implemented:
  official pic_parameter.ipynb unavailable in the repository.

## Cluster counts by case × mode (seed 0)

| Case | OFFICIAL | K2 | K4 | K8 |
|---|---:|---:|---:|---:|
| C1_burgers | 20 | 2 | 4 | 8 |
| C2_poisson_disk | 20 | 2 | 4 | 8 |
| C3_wave | 20 | 2 | 4 | 8 |
| C4_darcy_sem | 20 | 2 | 4 | 8 |

## W-RM by case × mode (mean ± std over 3 seeds)

| Case | Mode | Clusters | sym-res ↓ | held-out MSE | transfer MSE | params ↓ |
|---|---|---:|---:|---:|---:|---:|
| C1_burgers | OFFICIAL | 20 | 0.0408 ± 0.0095 | 0.00292 ± 0.00018 | 0.01206 ± 0.00070 | 481 |
| C1_burgers | K2 | 2 | 0.0459 ± 0.0046 | 0.00302 ± 0.00018 | 0.01120 ± 0.00097 | 121 |
| C1_burgers | K4 | 4 | 0.0392 ± 0.0009 | 0.00287 ± 0.00016 | 0.01147 ± 0.00093 | 161 |
| C1_burgers | K8 | 8 | 0.0446 ± 0.0078 | 0.00306 ± 0.00019 | 0.01213 ± 0.00131 | 241 |
| C2_poisson_disk | OFFICIAL | 20 | 1.1225 ± 0.1768 | 0.08210 ± 0.00343 | 0.06603 ± 0.00025 | 501 |
| C2_poisson_disk | K2 | 2 | 1.2367 ± 0.0729 | 0.08237 ± 0.00693 | 0.06632 ± 0.00045 | 141 |
| C2_poisson_disk | K4 | 4 | 1.3100 ± 0.1162 | 0.08642 ± 0.00274 | 0.06599 ± 0.00042 | 181 |
| C2_poisson_disk | K8 | 8 | 1.3751 ± 0.2117 | 0.08323 ± 0.00656 | 0.06593 ± 0.00037 | 261 |
| C3_wave | OFFICIAL | 20 | 0.1098 ± 0.0154 | 0.00787 ± 0.00137 | 0.64177 ± 0.01804 | 481 |
| C3_wave | K2 | 2 | 0.0968 ± 0.0720 | 0.01912 ± 0.00681 | 0.62029 ± 0.02153 | 121 |
| C3_wave | K4 | 4 | 0.1171 ± 0.0378 | 0.01003 ± 0.00300 | 0.62909 ± 0.01513 | 161 |
| C3_wave | K8 | 8 | 0.0980 ± 0.0144 | 0.00944 ± 0.00234 | 0.63530 ± 0.02347 | 241 |
| C4_darcy_sem | OFFICIAL | 20 | 0.1347 ± 0.0152 | 0.00097 ± 0.00009 | 0.02840 ± 0.00132 | 501 |
| C4_darcy_sem | K2 | 2 | 0.1785 ± 0.1015 | 0.00667 ± 0.00597 | 0.02910 ± 0.00348 | 141 |
| C4_darcy_sem | K4 | 4 | 0.2114 ± 0.0639 | 0.00158 ± 0.00055 | 0.02535 ± 0.00462 | 181 |
| C4_darcy_sem | K8 | 8 | 0.0632 ± 0.0181 | 0.00136 ± 0.00021 | 0.02990 ± 0.00245 | 261 |

## Head-to-head: W-RM (K4) vs S-RM structured vs plain

| Case | sym-res plain | sym-res W-RM(K4) | sym-res S-RM | MSE plain | MSE W-RM(K4) | MSE S-RM |
|---|---:|---:|---:|---:|---:|---:|
| C1_burgers | 0.0434 ± 0.0134 | 0.0392 ± 0.0009 | 0.0063 ± 0.0000 | 0.00288 ± 0.00016 | 0.00287 ± 0.00016 | 0.00301 ± 0.00022 |
| C2_poisson_disk | 0.6489 ± 0.6070 | 1.3100 ± 0.1162 | 0.0000 ± 0.0000 | 0.04874 ± 0.03017 | 0.08642 ± 0.00274 | 0.00324 ± 0.00069 |
| C3_wave | 0.0970 ± 0.0520 | 0.1171 ± 0.0378 | 0.0113 ± 0.0002 | 0.00883 ± 0.00185 | 0.01003 ± 0.00300 | 0.00051 ± 0.00034 |
| C4_darcy_sem | 0.1037 ± 0.0262 | 0.2114 ± 0.0639 | 0.0000 ± 0.0000 | 0.00131 ± 0.00032 | 0.00158 ± 0.00055 | 0.00025 ± 0.00009 |

## Verdict against pre-registered rules

- C1_burgers: W-RM(K4) sym-res 0.0392 vs S-RM 0.0063 vs plain 0.0434 → S-RM wins
- C2_poisson_disk: W-RM(K4) sym-res 1.3100 vs S-RM 0.0000 vs plain 0.6489 → S-RM wins
- C3_wave: W-RM(K4) sym-res 0.1171 vs S-RM 0.0113 vs plain 0.0970 → S-RM wins
- C4_darcy_sem: W-RM(K4) sym-res 0.2114 vs S-RM 0.0000 vs plain 0.1037 → S-RM wins

S-RM lower symmetry residual in 4/4 cases vs W-RM(K4).
