# Full-pipeline results: SpeRM (structure-constrained student) vs plain student

All numbers mean ± std over 3 seeds. Same teacher and distillation budget per case.

| Case | Structure | sym-res plain | sym-res struct | MSE plain | MSE struct | transfer plain | transfer struct | support ARI | sparsity | compression |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_burgers | parity | 0.0434 ± 0.0134 | 0.0063 ± 0.0000 | 0.0029 ± 0.0002 | 0.0030 ± 0.0002 | 0.0120 ± 0.0011 | 0.0123 ± 0.0011 | 0.8286 ± 0.2423 | 23.0000 ± 0.0000 | 9.0500 ± 0.0000 |
| C2_poisson_disk | angular_order | 0.6489 ± 0.6070 | 0.0000 ± 0.0000 | 0.0487 ± 0.0302 | 0.0032 ± 0.0007 | 0.0900 ± 0.0309 | 0.1478 ± 0.0009 | — | 294.0000 ± 0.0000 | 8.8200 ± 0.0000 |
| C3_wave | parity_conservation | 0.0970 ± 0.0520 | 0.0113 ± 0.0002 | 0.0088 ± 0.0019 | 0.0005 ± 0.0003 | 0.6351 ± 0.0301 | 0.6792 ± 0.0062 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 19.9600 ± 0.0000 |
| C4_darcy_sem | rot2 | 0.1037 ± 0.0262 | 0.0000 ± 0.0000 | 0.0013 ± 0.0003 | 0.0002 ± 0.0001 | 0.0287 ± 0.0004 | 0.0282 ± 0.0013 | — | 324.0000 ± 0.0000 | 8.8200 ± 0.0000 |

## Paired improvements (structure vs plain)

| Case | symmetry residual ↓ | student MSE ↓ | transfer MSE ↓ |
|---|---:|---:|---:|
| C1_burgers | +85.4% | -4.4% | -2.5% |
| C2_poisson_disk | +100.0% | +93.3% | -64.4% |
| C3_wave | +88.3% | +94.2% | -7.0% |
| C4_darcy_sem | +100.0% | +81.0% | +1.7% |

## Ablation: distillation vs direct supervision (fair control)

Direct control: student of identical width trained for the same number
of epochs on true labels, without a teacher. `sym gain > 0` means
distillation produced a cleaner symmetry signature than direct training.

| Case | support ARI (direct) | support ARI (distilled) | sym residual direct | sym residual distilled | distill sym gain |
|---|---:|---:|---:|---:|---:|
| C1_burgers | 0.8286 ± 0.2423 | 0.8286 ± 0.2423 | 0.0602 ± 0.0064 | 0.0545 ± 0.0096 | 10.1333 ± 8.4097 |
| C2_poisson_disk | — | — | 0.7197 ± 0.0753 | 0.6513 ± 0.0658 | 9.0333 ± 9.3528 |
| C3_wave | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.1485 ± 0.0806 | 0.1464 ± 0.0764 | 0.4000 ± 2.2730 |
| C4_darcy_sem | — | — | 0.0721 ± 0.0343 | 0.1107 ± 0.0326 | -113.2000 ± 127.8240 |

## C4 SEM resolution convergence (p-refinement)

Single spectral element; N is the polynomial degree. Full pipeline rerun
at each resolution with the same 3 seeds. Detailed report: `mesh_convergence.md`.

| N | pressure DOF | p-L2 (solver) | sym-res plain | sym-res structured | distill gain |
|---:|---:|---:|---:|---:|---:|
| 5 | 25 | 2.047e-03 | 0.2131 ± 0.1234 | 0.0000 ± 0.0000 | -62.6333 ± 59.5165 |
| 7 | 49 | 3.102e-05 | 0.1037 ± 0.0262 | 0.0000 ± 0.0000 | -113.2000 ± 127.8240 |
| 9 | 81 | 2.673e-07 | 0.0878 ± 0.0144 | 0.0000 ± 0.0000 | -23.3667 ± 41.9614 |
| 11 | 121 | 1.500e-09 | 0.0824 ± 0.0283 | 0.0000 ± 0.0000 | -28.5000 ± 28.5455 |