# EXP-0011 smoke report

Date: 2026-12-25

## Scope

This round created the independent EXP-0011 teacher-free main experiment. It
does not modify EXP-0009, EXP-0010, or the manuscript.

Files added:

- `run_teacher_free_main.py`
- `README.md`
- isolated `.venv/` with NumPy 1.26.4, SciPy 1.17.1 and PyTorch 2.2.2+cpu
- `smoke_teacher_free.json`
- `smoke_teacher_free_metric_bug.json` as a diagnostic record
- supporting download logs and local wheels

## Frozen comparison

- A single width-20 front end is trained directly on true labels for 250 epochs
  in formal mode.
- Both representations come from this same front end: spectral support and
  last-hidden-layer weight rows.
- Plain and S-RM students have width 20 and receive the same 300-epoch
  fine-tuning budget.
- W-RM uses the same front end and width-20 reconstruction, with no hard
  symmetry.
- Formal W-RM settings are OFFICIAL, K2, K4 and K8.
- No PINN teacher or distillation stage is instantiated.

## Smoke configuration

- Case: C1 Burgers
- Seed: 0
- Front-end epochs: 5
- Deployed epochs: 5
- Width: 20 for front end, plain, S-RM and W-RM
- W-RM modes: K4
- PyTorch threads: 2

The five-epoch values validate execution only and are not scientific results.

## QC outcome

`SMOKE_QC_PASS`

| Check | Result |
|---|---|
| Run completed | PASS |
| Errors | 0 |
| Teacher | none |
| Distillation | false |
| Finite metrics | PASS |
| S-RM symmetry residual on corrected grid | `1.0750324087855152e-08` |
| S-RM parameter count | 481 |
| W-RM K4 parameter count | 161 |
| Resume behaviour | PASS (`SKIP C1 seed 0`) |

## Metric defect found and corrected

The inherited one-dimensional residual used
`np.linspace(-1, 1, 512, endpoint=False)`. With an even half-open grid,
`grid[::-1]` is not equal to `-grid`. Consequently, an exactly odd function has
a spurious nonzero floor:

- exact `sin(pi*x)`, old grid: `0.012271769298308949`
- exact `sin(pi*x)`, corrected grid: `0`

The first smoke on the inherited grid reported a constrained residual of
`0.0065333648453651805`. On a closed 513-point grid spanning `[-1, 1]` with both
endpoints included, the same architecture-level satisfaction is measured as
`1.0750324087855152e-08`.

The first smoke is retained in `smoke_teacher_free_metric_bug.json`; it is not a
valid result for the corrected experiment. EXP-0011 records cannot be compared
numerically with old C1/C3 residuals until the old metric is re-evaluated or the
manuscript metric is explicitly changed.

## Consequences requiring confirmation

1. The manuscript's old C1/C3 residual reductions were measured with the
   half-open grid. Their lower bound is partly a measurement artifact, so all
   affected values and percentage reductions must be recomputed before use in a
   revised manuscript.
2. Removing the teacher eliminates the old teacher/student parameter ratio that
   supported the reported 9--20x compression claim. EXP-0011 records raw
   parameter counts but does not manufacture a replacement compression metric.
3. A teacher-free W-RM baseline is newly implemented. Its results must replace
   the old teacher+distillation W-RM baseline in the main comparison.
4. The formal C1--C5 x five-seed run has not been started. Formal runtime and
   scientific conclusions must be established before any manuscript number is
   changed.

## Confirmed decisions

On 2026-12-25 the user confirmed that:

1. EXP-0011 adopts the corrected closed 513-point symmetry-residual grid.
2. Old C1/C3 metrics measured with the defective grid may be recalculated, and
   they must not be mixed with corrected EXP-0011 values.
3. The old 9--20x teacher/student compression claim is deleted or redefined.
   The teacher-free main experiment records raw parameter counts and reports
   W-RM tied-model parameter reduction separately.

## Next gate

The formal C1--C5 x five-seed run may start. No manuscript result may be updated
until the run, aggregation, and QC are complete.
