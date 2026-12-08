# Spectral structure discovery for physics-informed neural networks via knowledge distillation and modal relation matrices

Code and numerical results for the manuscript of the same title.

> **Status.** The manuscript is under double-blind review. This repository is private during review and
> will be made public upon acceptance. No author-identifying information is included in the code or data.

---

## What this repository contains

The study asks two questions left open by the Ψ-NN framework:

1. Does the **representation** in which structure is sought matter more than the clustering mechanism?
2. Is the **distillation step** itself essential?

To answer them we implement a full `teacher → distill → extract → reconstruct → finetune` pipeline in two
variants that share the teacher, the distillation schedule and every training budget:

| Branch | Structure representation | Constraint imposed on the student |
|---|---|---|
| **W-RM** (Ψ-NN-style baseline) | weight space — hierarchical clustering of weight magnitudes | same-cluster parameter tying, **no** hard symmetry |
| **S-RM** (SpeRM, proposed) | spectral modal space — relation matrix on modal coefficients | hard architectural symmetry (antisymmetrization / orbit averaging) |

Four PDE cases span parity, rotational symmetry, parity-plus-conservation, and a real spectral-element
Darcy solve, so the central result rests on the discrete solution of an actual PDE rather than a
constructed field.

## Headline results

Symmetry residual (functional) and held-out MSE, mean over 5 seeds, at a matched width-20 budget:

| Case | sym-res plain → structured | held-out MSE plain → structured | compression |
|---|---|---|---|
| C1 Burgers (odd parity) | 0.0455 → **0.0063** (−86.1%) | 0.0029 → 0.0029 (+1.5%)* | 9.05× |
| C2 Poisson disk (rot. m=3) | 0.6646 → **0.0000** (−100%) | 0.0475 → **0.0034** (+92.9%) | 8.82× |
| C3 standing wave (parity+cons.) | 0.1021 → **0.0113** (−88.9%) | 0.0082 → **0.0006** (+92.5%) | 19.96× |
| C4 SEM Darcy (rot. m=2) | 0.1400 → **0.0000** (−100%) | 0.0013 → **0.0002** (+83.7%) | 8.82× |

\* The C1 mean is positive only because of one seed; 4/5 seeds are slightly worse, so the +1.5% should
not be read as a reliable accuracy gain.

The paper also reports results that do **not** favour the method, and they are reproduced here without
suppression: cross-parameter transfer is not systematically improved (C2 degrades by 58.5%), and an
equal-width, equal-budget distillation ablation shows distillation is not uniformly beneficial
(−113% structure-signature gain on C4).

## Repository layout

```
method/                  core implementation
  cases.py               C1–C4 reference solutions (pseudo-spectral, analytic, SEM)
  common.py              teacher / distillation / student training utilities
  pipeline.py            full per-case pipeline: teacher → distill → extract → reconstruct → finetune
  sem/                   spectral-element solver for the 2D Darcy case (GLL, p-refinement)

scripts/
  run_all.py             main sweep: 4 cases × 5 seeds → results/raw/full_results.json
  analyze.py             aggregate to mean ± std → results/summary.md
  run_mesh_convergence.py  C4 p-refinement study (N = 5,7,9,11)

results/
  raw/full_results.json          authoritative per-seed records (20 = 4 cases × 5 seeds)
  raw/mesh_convergence.json      per-resolution solver + student records
  summary.md                     aggregated main table
  mesh_convergence.md            resolution study table
  CHANGELOG.md                   provenance of every number quoted in the manuscript

experiment/
  EXP-0003_convergence/   SEM resolution study (Figure 8, Table 6)
  EXP-0004_WRM_baseline/  W-RM head-to-head baseline (Table 2)
  EXP-0005_robustness/    label-noise robustness on C4 (Table 7)

Figure/Data/FIG-0001…0005/    one folder per manuscript figure:
  code/plot.py            plotting script
  data/*_source.csv       exact numbers behind every drawn element
  exports/                PDF / PNG / SVG
  caption.md, task.json   caption text and provenance

paper/                   manuscript source
  manuscript_v4_submission.tex / .pdf    anonymized submission version (LaTeX)
  manuscript_v4_submission.md            Markdown working copy
  figures/                               figure files included by the .tex
```

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# main table (4 cases × 5 seeds); ~minutes on CPU, no GPU required
python scripts/run_all.py
python scripts/analyze.py            # -> results/summary.md

# C4 spectral-element resolution study (N = 5,7,9,11)
python scripts/run_mesh_convergence.py

# W-RM head-to-head baseline and label-noise robustness
python experiment/EXP-0004_WRM_baseline/run_wrm.py
python experiment/EXP-0005_robustness/run_exp0005.py
```

All runs are CPU-only; the whole sweep fits in memory of a laptop. Determinism is controlled by an
explicit seed per run (`seed ∈ {0,1,2,3,4}` for the main table).

## Reproducing the figures

Each figure directory is self-contained: `data/*_source.csv` holds the exact numbers, `code/plot.py`
regenerates the vector PDF from them. The field maps in `FIG-0005_field_maps` are re-materialized from
the seed-0 models under the frozen protocol; their held-out errors reproduce the main table to six
decimal places.

## Environment

Python 3.11.9 · PyTorch 2.2.2 · NumPy 1.26.4 · SciPy 1.17.1 · Matplotlib 3.8.4 · pandas 2.2.3

## Scope and limitations

- Evidence for label-noise robustness is **C4 only**; input-coordinate noise and distribution shift
  were not tested.
- The W-RM baseline uses the calibrated `K = 4` clustering; the literal Ψ-NN threshold `δ = 0.1`
  degenerates to one cluster per weight row on a width-20 student and is reported as a protocol
  limitation rather than silently tuned away.
- The symmetry family is fixed by the case; automatic structure re-discovery under a regime change is
  an open problem, not a solved one here.
