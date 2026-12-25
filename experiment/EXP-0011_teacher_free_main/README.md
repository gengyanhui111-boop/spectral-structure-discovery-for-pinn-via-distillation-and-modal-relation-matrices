# EXP-0011 teacher-free main pipeline

This experiment replaces knowledge distillation as the manuscript's main front
end. It is isolated from EXP-0009 and EXP-0010 and does not modify their data.

## Fixed comparison

- A single width-20 front-end student is trained directly on the true training
  labels for 250 epochs.
- Its spectral support and its last-hidden-layer weight rows are the competing
  representations for S-RM and W-RM.
- Plain and S-RM students have width 20 and are fine-tuned for 300 epochs on the
  same true labels.
- W-RM uses the same directly supervised front end and the same width-20
  reconstruction, with average-linkage HAC over absolute weight rows.
- The one-dimensional symmetry residual is evaluated on 513 points spanning
  `[-1, 1]` with both endpoints included. This makes the grid exactly invariant
  under x -> -x; a half-open even-sized grid creates a spurious residual floor
  even for an exact odd function.
- The old teacher/student 9--20x compression claim is removed from the
  teacher-free main comparison. Parameter counts remain recorded, and W-RM's
  tied-model parameter reduction is reported separately.
- The formal grid is C1--C5 x seeds 0--4, with W-RM modes OFFICIAL, K2, K4 and
  K8.
- No PINN teacher or distillation stage is instantiated.

## Smoke test

The smoke test is C1, seed 0, five training epochs and K4 only. It writes to
`smoke_teacher_free.json` and is never pooled with formal results.

```powershell
& $python experiment/EXP-0011_teacher_free_main/run_teacher_free_main.py --smoke
```

## Formal run

Do not start this command until the smoke output and protocol audit have been
accepted.

```powershell
& $python experiment/EXP-0011_teacher_free_main/run_teacher_free_main.py
```

The formal run writes incrementally to `teacher_free_main.json`. An interrupted
run can be resumed; completed case-seed pairs are skipped, while incompatible
configuration files are rejected.

The first local smoke in `smoke_teacher_free_metric_bug.json` is retained as a
diagnostic record. It used the inherited half-open grid and is not a valid
result for the corrected experiment.

`teacher_free_main_invalid_c2_prior.json` is also retained as a diagnostic
record. Its C2 branch failed to enable the order-3 rotational constraint. The
runner now enables rotation for both `angular_order` and `rot2`, and aborts a
case-seed record if a hard-constrained S-RM residual exceeds `1e-4`.

On 2026-12-25 the corrected closed grid, recalculation policy for affected old
C1/C3 metrics, and removal of the old compression claim were confirmed by the
user. Old C1/C3 values must not be mixed directly with EXP-0011 values.
