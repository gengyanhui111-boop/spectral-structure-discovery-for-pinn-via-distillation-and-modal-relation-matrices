# Spectral structure discovery for physics-informed neural networks via modal relation matrices

This repository contains the code, numerical records, figure sources and manuscript source for the Nature Communications submission **“Representation, not clustering, governs automatic structure discovery in neural PDE solvers”**.

> **Status.** Public repository for the submitted manuscript. All benchmark numbers in the manuscript come from the PINN-teacher pipeline in `experiment/EXP-0009_pinn_teacher/`.

---

## Research questions

The study asks two questions left open by the Ψ-NN framework:

1. Does the **representation** in which structure is sought matter more than the clustering mechanism?
2. Is the **distillation step** itself essential?

We implement a full `teacher → distill → extract → reconstruct → finetune` pipeline in two variants that share the teacher, the distillation schedule and every training budget:

| Branch | Structure representation | Constraint imposed on the student |
|---|---|---|
| **W-RM** (Ψ-NN-style weight-tying baseline) | weight space — hierarchical clustering of weight magnitudes | same-cluster parameter tying, **no** hard symmetry |
| **S-RM** (proposed) | spectral modal space — active modal support from Fourier coefficients | hard architectural symmetry (antisymmetrization / orbit averaging) |

Five PDE cases span parity, rotational symmetry, parity-plus-conservation, a manufactured spectral-element Darcy solve and a non-manufactured Darcy problem solved from an independent physical source.

## Headline results

Symmetry residual (functional) and held-out MSE, mean over five seeds, at a matched width-20 budget:

| Case | sym-res plain → structured | held-out MSE plain → structured | compression |
|---|---|---|---|
| C1 Burgers (odd parity) | 0.0455 → **0.0063** (−86.1%) | 0.0029 → 0.0029 (+1.5%)* | 9.18× |
| C2 Poisson disk (rot. m=3) | 0.6646 → **0.0000** (−100%) | 0.0475 → **0.0034** (+92.9%) | 8.82× |
| C3 standing wave (parity+cons.) | 0.1021 → **0.0113** (−88.9%) | 0.0082 → **0.0006** (+92.5%) | 20.16× |
| C4 SEM Darcy (rot. m=2) | 0.1400 → **0.0000** (−100%) | 0.0013 → **0.0002** (+83.7%) | 8.82× |

\* The C1 mean is positive only because of one seed; 4/5 seeds are slightly worse, so the +1.5% should not be read as a reliable accuracy gain.

The repository also preserves results that do **not** favour the method: cross-parameter transfer is not systematically improved, the W-RM baseline fails to induce the target symmetry in 4/4 cases, and distillation under the physics-informed teacher is mostly harmful.

## Repository layout

```text
method/
  cases.py               C1–C5 reference solutions (pseudo-spectral, analytic, SEM)
  common.py              distillation / student training utilities
  pinn_teacher.py        physics-informed teacher with PDE/IC/BC/observation losses
  pipeline.py            full per-case pipeline with TEACHER_MODE=pinn support
  sem/                   spectral-element solver for the Darcy cases

experiment/EXP-0009_pinn_teacher/
  run_all_pinn.py        main sweep: 5 cases × 5 seeds
  run_downstream.sh     下游 W-RM / representation / noise / mesh runs
  run_wrm_pinn.py        W-RM head-to-head baseline
  run_representation_pinn.py
  run_noise_pinn.py
  run_mesh_pinn.py
  summarize_pinn.py
  full_results_pinn.json, wrm_results_pinn.json, results_pinn.json,
  noise_results_pinn.json, mesh_convergence_pinn.json, summary_pinn.md

experiment/EXP-0010_controls_and_stats/
  run_controls_and_seeds.py  C1/C4 ten-seed oracle and teacher-free controls
  analyze_controls_stats.py  seed-0 QC and 10,000-resample bootstrap CIs
  raw_controls_stats.json, summary_controls_stats.md, execution-report.md

Figure/Data/
  FIG-0001_结构约束主结果, FIG-0002_蒸馏消融,
  FIG-0003_SEM分辨率收敛, FIG-0004_方法流程图,
  FIG-0005_field_maps, FIG-0006_表示依赖性动机
  code/plot.py           plotting script
  data/                  exact numbers behind every drawn element
  exports/               PDF / PNG / SVG figures

paper/
  manuscript_v6_nc.tex / .pdf    main submission version
  supplementary_nc.tex / .pdf    supplementary information
  figures/                       figure files included by the .tex
```

## Reproducing the main results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export TEACHER_MODE=pinn
export PINN_EPOCHS=3000
export PINN_W_OBS=3.0

python experiment/EXP-0009_pinn_teacher/run_all_pinn.py
bash experiment/EXP-0009_pinn_teacher/run_downstream.sh
python experiment/EXP-0009_pinn_teacher/summarize_pinn.py

# C1/C4 ten-seed controls and bootstrap intervals
SEEDS=0,1,2,3,4,5,6,7,8,9 ONLY_CASES=C1,C4 \
python experiment/EXP-0010_controls_and_stats/run_controls_and_seeds.py
python experiment/EXP-0010_controls_and_stats/analyze_controls_stats.py
```

All runs are CPU-only. Determinism is controlled by explicit seeds (`seed ∈ {0,1,2,3,4}` for the main table; three seeds for the W-RM/representation analyses; `0–2` for the resolution study).

## Reproducing the figures

Each figure directory is self-contained: `data/` holds the exact numbers, and `code/plot.py` regenerates the vector PDF. The field maps are re-materialized from seed-0 models under the frozen PINN-teacher protocol.

## Environment

Python 3.11.9 (EXP-0009) / 3.11.15 (EXP-0010 controls) · PyTorch 2.2.2 · NumPy 1.26.4 · SciPy 1.17.1 · Matplotlib 3.8.4 · pandas 2.2.3

## Scope and limitations

- The W-RM baseline is a faithful weight-tying instantiation, not a bit-exact replica of the original Ψ-NN relation matrix with sign and permutation semantics.
- Robustness to label noise is tested on C4 only; input-coordinate noise and distribution shift were not tested.
- The symmetry family is fixed by the case. Automatic structure re-discovery under a regime change remains an open problem.
