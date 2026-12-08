# Evaluation Targets

Four scored experiments, one per PDE case. Each compares the spectral relation matrix (S-RM, proposed) against the weight relation matrix (W-RM, Ψ-NN reproduction) through the **identical** teacher→distillation→extraction→reconstruction→finetuning pipeline. The only variable is the representation in which the relation matrix is built.

## Common metrics (all four cases)

- `ari_structure` (primary for discoverability): adjusted Rand index of extracted relation clusters vs. known ground-truth structure labels (modal parity / angular order / energy-coupled groups / Galerkin coupling motif). Higher is better.
- `sparsity_ratio` (primary for compactness): units needed for 99% energy — grid nodes / spectral modes. Higher is better.
- `compression_ratio`: teacher trainable parameters / reconstructed student trainable parameters. Higher is better.
- `student_mse`: held-out MSE of the reconstructed student. Lower is better.
- `transfer_mse_ratio`: MSE(student on unseen parameter) / MSE(student on training parameter). Lower is better.

## Case-specific ground truth

| Case | Structure label | Structure type |
|---|---|---|
| C1 Burgers | sign of Im/Re of Fourier coefficient | parity |
| C2 Poisson disk | angular Fourier order m | rotational |
| C3 wave equation | parity × energy-coupled pairs | conservation |
| C4 Darcy | active Galerkin coupling pairs | modal coupling |

## Reference values (Ψ-NN-style W-RM baseline, to be filled by `scripts/baseline.sh`)

Reference cohort: one W-RM run per case, 3 seeds. Headroom: ARI upper bound 1.0; sparsity ratio unbounded; compression ratio unbounded above, student MSE bounded below by teacher MSE.

## Constraint page

See `CONSTRAINTS.md`. In particular: structural labels are used **only for evaluation**, never in training or architecture search; both methods share the teacher and distillation budget.
