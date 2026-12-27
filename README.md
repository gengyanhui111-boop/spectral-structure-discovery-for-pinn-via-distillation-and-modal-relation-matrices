# Hard symmetry constraints for neural PDE surrogates

This repository is the public code and source-data archive for the manuscript
**"Hard symmetry constraints drive neural PDE surrogate performance for known
symmetries."**

It contains only the software, final numerical records, and figure-source data
used by the present manuscript. Manuscript drafts, preliminary experiments,
superseded result sets, and development diagnostics are not included.

## Repository layout

```text
method/
  cases.py                    C1-C5 reference solutions
  common.py                   MLPs, training utilities, and metrics
  sem/                        spectral-element Darcy reference solver

experiment/EXP-0011_teacher_free_main/
  run_teacher_free_main.py    formal teacher-free driver
  analyze_teacher_free.py     aggregation and quality control
  calculate_paired_statistics.py
                              paired-seed descriptive bootstrap

experiment/EXP-0012_factor_controls/
  run_factor_controls.py      clustering-linkage and hard-symmetry controls
  analyze_factor_controls.py  aggregation

experiment/EXP-0013_stress_suite/
  run_stress_suite.py         independent three-case stress suite
  analyze_stress_suite.py     aggregation and descriptive uncertainty

experiment/EXP-0006_numerical_verification/
  verify.py                   SEM and case-structure numerical checks
  verification_report.json    frozen numerical-integrity results

Source_Data/
  main results, factor controls, stress-suite records, paired statistics,
  representation metrics, parameter counts, solver convergence, and field data
```

## Reproduction

The recorded environment uses Python 3.12.13, PyTorch 2.2.2+cpu,
NumPy 1.26.4, SciPy 1.17.1, Matplotlib 3.8.4, and pandas 2.2.3.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the formal teacher-free experiment:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python experiment/EXP-0011_teacher_free_main/run_teacher_free_main.py

python experiment/EXP-0011_teacher_free_main/analyze_teacher_free.py
python experiment/EXP-0011_teacher_free_main/calculate_paired_statistics.py
```

Run the factor controls and stress suite after changing to the repository root:

```bash
python experiment/EXP-0012_factor_controls/run_factor_controls.py
python experiment/EXP-0012_factor_controls/analyze_factor_controls.py
python experiment/EXP-0013_stress_suite/run_stress_suite.py
python experiment/EXP-0013_stress_suite/analyze_stress_suite.py
```

The frozen records in `Source_Data/` are the inputs for the manuscript figures
and tables. The symmetry-residual grid uses 513 points spanning `[-1, 1]`,
including both endpoints and zero.

## Scope

The symmetry family is fixed by each case. The method does not claim automatic
symmetry discovery. The W-RM branch is a faithful weight-tying instantiation of
the baseline rather than a bit-exact reconstruction of the complete Ψ-NN
relation-matrix semantics. Support-ARI is defined for the one-dimensional
parity cases; a polar-basis definition for two-dimensional structures remains
an open extension.

The five-seed intervals are descriptive paired-bootstrap intervals and are not
significance tests.

## License

- Software in this repository is licensed under the MIT License; see
  [`LICENSE`](LICENSE).
- The files in [`Source_Data/`](Source_Data/) are licensed under the Creative
  Commons Attribution 4.0 International License (CC BY 4.0); see
  [`Source_Data/LICENSE.md`](Source_Data/LICENSE.md).
