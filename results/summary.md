# Full-pipeline results: SpeRM (structure-constrained student) vs plain student

All numbers mean ± std over 5 seeds [0, 1, 2, 3, 4]. Same teacher and distillation budget per case.

| Case | Structure | sym-res plain | sym-res struct | MSE plain | MSE struct | transfer plain | transfer struct | support ARI | sparsity | compression |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_burgers | parity | 0.0455 ± 0.0111 | 0.0063 ± 0.0000 | 0.0029 ± 0.0002 | 0.0029 ± 0.0002 | 0.0118 ± 0.0009 | 0.0120 ± 0.0009 | 0.8972 ± 0.2056 | 23.0000 ± 0.0000 | 9.0500 ± 0.0000 |
| C2_poisson_disk | angular_order | 0.6646 ± 0.5778 | 0.0000 ± 0.0000 | 0.0475 ± 0.0337 | 0.0034 ± 0.0006 | 0.0942 ± 0.0324 | 0.1493 ± 0.0019 | — | 294.0000 ± 0.0000 | 8.8200 ± 0.0000 |
| C3_wave | parity_conservation | 0.1021 ± 0.0498 | 0.0113 ± 0.0003 | 0.0082 ± 0.0017 | 0.0006 ± 0.0005 | 0.6392 ± 0.0239 | 0.6821 ± 0.0063 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 19.9600 ± 0.0000 |
| C4_darcy_sem | rot2 | 0.1400 ± 0.0853 | 0.0000 ± 0.0000 | 0.0013 ± 0.0003 | 0.0002 ± 0.0001 | 0.0292 ± 0.0009 | 0.0280 ± 0.0011 | — | 324.0000 ± 0.0000 | 8.8200 ± 0.0000 |

## Paired improvements (structure vs plain)

| Case | symmetry residual ↓ | student MSE ↓ | transfer MSE ↓ |
|---|---:|---:|---:|
| C1_burgers | +86.1% | +1.5% | -1.3% |
| C2_poisson_disk | +100.0% | +92.9% | -58.5% |
| C3_wave | +88.9% | +92.5% | -6.7% |
| C4_darcy_sem | +100.0% | +83.7% | +4.0% |

## Ablation: distillation vs direct supervision (fair control)

Direct control: student of identical width trained for the same number
of epochs on true labels, without a teacher. `sym gain > 0` means
distillation produced a cleaner symmetry signature than direct training.

| Case | support ARI (direct) | support ARI (distilled) | sym residual direct | sym residual distilled | distill sym gain |
|---|---:|---:|---:|---:|---:|
| C1_burgers | 0.8972 ± 0.2056 | 0.8972 ± 0.2056 | 0.0630 ± 0.0152 | 0.0476 ± 0.0124 | 19.4400 ± 25.2483 |
| C2_poisson_disk | — | — | 0.5419 ± 0.2393 | 0.4514 ± 0.2539 | 23.3600 ± 18.9835 |
| C3_wave | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.1497 ± 0.0655 | 0.1527 ± 0.0645 | -2.2400 ± 4.3624 |
| C4_darcy_sem | — | — | 0.0733 ± 0.0282 | 0.0896 ± 0.0399 | -57.0800 ± 121.2809 |

## C4 SEM resolution convergence (p-refinement)

Single spectral element; N is the polynomial degree. Full pipeline rerun
at each resolution with the same 3 seeds. Detailed report: `mesh_convergence.md`.

| N | pressure DOF | p-L2 (solver) | sym-res plain | sym-res structured | distill gain |
|---:|---:|---:|---:|---:|---:|
| 5 | 25 | 2.047e-03 | 0.2131 ± 0.1234 | 0.0000 ± 0.0000 | -62.6333 ± 59.5165 |
| 7 | 49 | 3.102e-05 | 0.1037 ± 0.0262 | 0.0000 ± 0.0000 | -113.2000 ± 127.8240 |
| 9 | 81 | 2.673e-07 | 0.0878 ± 0.0144 | 0.0000 ± 0.0000 | -23.3667 ± 41.9614 |
| 11 | 121 | 1.500e-09 | 0.0824 ± 0.0283 | 0.0000 ± 0.0000 | -28.5000 ± 28.5455 |