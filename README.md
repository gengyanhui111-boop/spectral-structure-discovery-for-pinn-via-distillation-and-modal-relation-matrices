# Spectral symmetry constraints for neural PDE solvers

This repository is the code and numerical-data archive for the manuscript
**“Spectral symmetry constraints outperform weight-tying surrogates in neural
PDE solvers.”**

The submission's main protocol is **teacher-free**. All main numerical results
come from `experiment/EXP-0011_teacher_free_main/`; the teacher and
distillation pipeline preserved under EXP-0009/EXP-0010 is historical
development material and is not used for any claim in the submitted version.

## Main comparison

A single directly supervised width-20 front-end network supplies both
representations:

| Branch | Representation | Constraint | Hard symmetry |
|---|---|---|---|
| S-RM | Fourier modal support | parity projection or m-fold orbit averaging | yes |
| W-RM | last-hidden-layer weight rows | same-cluster parameter tying | no |

Plain and constrained students use the same width-20 reconstruction and matched
300-epoch fine-tuning budget. The formal experiment covers five PDE cases and
seeds 0--4. No PINN teacher or distillation stage is instantiated. Because the
two branches also differ in clustering linkage and final constraint, they
compare complete constructions and do not isolate clustering as a single
causal factor.

## Main results

Mean over five seeds:

| Case | symmetry residual plain to S-RM | held-out MSE plain to S-RM | MSE gain |
|---|---:|---:|---:|
| C1 Burgers | 0.04772 to 8.63e-09 | 0.00293 to 0.00288 | +1.5% |
| C2 Poisson disk | 0.66457 to 2.82e-07 | 0.04750 to 0.00336 | +92.9% |
| C3 wave | 0.09864 to 1.30e-08 | 0.00825 to 0.00062 | +92.5% |
| C4 manufactured SEM Darcy | 0.13999 to 0 | 0.00132 to 0.00022 | +83.7% |
| C5 source-driven SEM Darcy | 0.45305 to 0 | 0.01205 to 0.00964 | +20.0% |

C1 improves on 1/5 seeds and C5 on 4/5; both are reported as
direction-inconsistent accuracy results. Descriptive paired-bootstrap
intervals remain above zero for C2–C4 and cross zero for C1 and C5.
Cross-parameter transfer is not systematically improved.

## Archive layout

```text
method/
  cases.py                   C1–C5 reference solutions
  common.py                  MLPs, training and metrics
  sem/                       spectral-element Darcy solver

experiment/EXP-0011_teacher_free_main/
  run_teacher_free_main.py   formal teacher-free driver
  analyze_teacher_free.py    aggregation and QC
  calculate_v8_statistics.py paired-seed bootstrap and direction counts
  teacher_free_main.json     raw 25-record formal result
  summary_teacher_free.json  complete aggregate result
  v8_statistics.json         five-seed descriptive uncertainty
  formal_run_report.md       protocol, results and QC
  generate_v7_artifacts.py   source tables and main/SI plots
  generate_v7_field_maps.py  seed-0 field materialization
  generate_v8_figures.py     two-panel representation diagnostics

Source_Data/v8/
  main_results_per_seed.csv
  main_results_summary.csv
  wrm_results_per_seed.csv
  transfer_results.csv
  representation_metrics.csv
  parameter_counts.csv
  solver_convergence.csv
  paired_statistics.json
  paired_statistics.md
  fields_C1..C4.npz

Figure/Data/EXP-0011_v8/exports/
  final v8 main and SI figures
```

The retained `teacher_free_main_invalid_c2_prior.json` and
`smoke_teacher_free_metric_bug.json` are provenance diagnostics only. Neither is
included in formal summary tables.

## Reproducing the main results

Python 3.12.13; exact package versions:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Formal run:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python experiment/EXP-0011_teacher_free_main/run_teacher_free_main.py

python experiment/EXP-0011_teacher_free_main/analyze_teacher_free.py
python experiment/EXP-0011_teacher_free_main/calculate_v8_statistics.py
```

The driver resumes completed case-seed pairs and refuses to mix incompatible
configurations. Formal output records Python, NumPy, SciPy and PyTorch
versions, source hashes and the exact teacher-free configuration.

Frozen environment:

- Python 3.12.13
- PyTorch 2.2.2+cpu
- NumPy 1.26.4
- SciPy 1.17.1
- Matplotlib 3.8.4
- pandas 2.2.3
- CPU only

## Symmetry-residual grid

The 1D residual uses 513 points spanning [-1, 1], including both endpoints and
zero, so the grid is exactly invariant under x -> -x. A half-open even-size grid
produces a spurious floor even for an exact odd function and is not used in
EXP-0011.

## Scope

- The symmetry family is fixed by each case; the method does not claim de novo
  symmetry discovery.
- The W-RM branch is a faithful weight-tying instantiation, not a bit-exact
  reconstruction of the complete Ψ-NN relation-matrix semantics.
- Support-ARI is defined for the 1D parity cases; a polar-basis ARI remains an
  open extension for 2D symmetry.
- The committed records are descriptive five-seed computational experiments,
  not a significance-testing claim.
- Because representation, clustering linkage and the final constraint differ,
  the study compares complete constructions and does not isolate clustering
  as a sole cause.
