# Research Constraints

## Fair-comparison protocol

1. **Shared teacher.** Both W-RM and S-RM extract structure from the same distilled student, which is trained from the same teacher with the same distillation schedule. No method gets extra training budget.
2. **Same student capacity budget.** Both reconstructed students are constrained to a comparable trainable-parameter count (±20%). A method may not win compression by simply shrinking the network.
3. **No label leakage.** Ground-truth structure labels (parity, angular order, coupling motif) are computed from reference solutions **for scoring only**. They are not used to construct the relation matrix, choose clusters, or design the student architecture during training. Cluster count K is fixed by physical prior knowledge stated in the paper (e.g., K=2 for parity), not tuned on ARI.
4. **Fixed case set.** The four cases in DESIGN.md are fixed before running. No post-hoc addition of favorable cases.
5. **Honest negative results.** Transfer gains below 5% must be reported as weak/unsupported, not reframed as success.

## Reproducibility

- Python 3.11; numpy, scipy, torch (CPU is sufficient); fixed seeds {0,1,2}.
- All raw metrics written to `results/raw/*.json`; no manual editing of results.
- Any implementation fix after a result is recorded must be logged in `results/CHANGELOG.md`.

## Scientific scope

- This is a representation study, not a claim of universal superiority. Claims are limited to the tested cases and structures.
- No theoretical proof is claimed unless actually derived; empirical sparsity is reported as such.
