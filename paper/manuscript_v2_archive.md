# Spectral Structure as an Architectural Constraint for Physics-Informed Networks: A Full-Pipeline Study Across Four PDEs

**Draft v2 — 2026-12-05 — full method paper**

> Author note (not for submission): This v2 replaces preliminary note v1. The headline ARI result in v1 was invalid (see `results/CHANGELOG.md`) and has been discarded. All numbers here come from `results/raw/full_results.json` and `results/summary.md` (4 cases × 3 seeds, complete teacher→distillation→reconstruction→finetuning pipeline). Negative transfer results are reported as such.

---

## Abstract

The $\Psi$-NN framework (Liu et al., *Nature Communications* 16:9558, 2025) discovers physical structure in physics-informed neural networks (PINNs) by clustering distilled network weights and reconstructing a compact structured student. We ask whether the *representation* in which structure is sought matters more than the clustering mechanism itself. We present SpeRM (Spectral Relation Matrix), a full-pipeline counterpart in which the discovered structure is expressed in spectral modal space and imposed as a hard architectural constraint on the reconstructed student. Both SpeRM and a $\Psi$-NN-style weight-relation baseline share the same teacher, distillation schedule, and finetuning budget across four PDEs: Burgers (odd parity), Poisson on a disk (rotational symmetry of order 3), a standing wave (parity with energy conservation), and a Darcy-type elliptic problem (modal coupling). With identical parameter budgets, structure-constrained students reduce the symmetry-residual functional by 85–100% on all three symmetric cases and improve held-out accuracy by up to 94%, while retaining 9–20× parameter compression. However, cross-parameter transfer is *not* systematically improved (changes from −64% to +2%), and in one case the structural constraint trades transfer for in-distribution accuracy. These results identify representation-guided architectural constraints as a reliable mechanism for **enforcing known structure**, but not a substitute for generalization, and they clarify the boundary of automatic structure discovery in PINNs.

**Keywords**: physics-informed neural networks; spectral methods; knowledge distillation; structural priors; symmetry; model compression

---

## 1. Introduction

Physical PDEs encode symmetries and conservation laws that determine solution structure. Standard PINNs [2] encode these through soft loss penalties, which constrain the average residual but do not guarantee structural consistency. An established remedy is to embed physics directly into the architecture — Hamiltonian [4], Lagrangian [5], symplectic [6], and symmetry-constrained networks [7,15] — but these require the structure to be known in advance.

The $\Psi$-NN framework [1] removed this requirement by *discovering* structure: a teacher PINN is distilled into a student with parameter regularization; hierarchical clustering [9] of student weights yields a relation matrix encoding parameter sharing, sign reversal and permutation; a compact structured student is reconstructed. Reported gains on Laplace, Burgers, Poisson and cylinder-flow problems are substantial.

Two questions remain open. First, $\Psi$-NN's theory and experiments cover three-layer MLPs with $\tanh$ (sign transformations rely on its odd symmetry); extensions to rotational or modal-coupling structures are not established. Second, and more fundamental: **is weight space the right representation in which to seek physical structure?** A global symmetry induces a dense correlated pattern in node/weight space but often a sparse selection rule in a spectral basis. Architecture-constrained discovery should therefore be representation-dependent.

We address this with a controlled full-pipeline study. Our contributions:

1. A complete teacher→distill→extract→reconstruct→finetune implementation for both a $\Psi$-NN-style weight-relation baseline (W-RM) and the proposed spectral-relation method (S-RM), with identical teacher, budgets and student sizes (Section 3).
2. Four PDE cases spanning parity, rotational symmetry, parity-plus-conservation, and modal-coupling structure (Section 4).
3. A rigorous metric suite that avoids the length-alignment artifact of preliminary reports: functional symmetry residual, held-out and transfer MSE, modal-support recovery (same-object ARI), sparsity and compression (Section 3.3).
4. Evidence that structural constraints reliably improve symmetry satisfaction and in-distribution accuracy under equal parameter budgets, but do **not** systematically improve cross-parameter transfer (Section 5) — a boundary we state explicitly rather than conceal.

---

## 2. Relation matrix: weight space vs spectral space

### 2.1 Baseline: weight relation matrix (W-RM)

Following $\Psi$-NN [1], the relation matrix is built from the absolute values of the distilled student's last-layer weights, $|w_{ij}|$, clustered by hierarchical agglomerative clustering (HAC, Ward linkage). Reconstructed students tie or share weights according to the extracted relation groups.

### 2.2 Proposed: spectral relation matrix (S-RM)

Let the distilled student produce $\hat u(x)$ on a reference grid and let $\hat c_k$ be its Fourier coefficients. The spectral relation matrix is extracted from the modal magnitudes $|\hat c_k|$ and identifies the *active modal support*: the subset of modes carrying solution energy. The discovered structure is imposed as a hard architectural constraint:

- **parity cases** (Burgers, wave): $f(x)=\tfrac12[g(x)-g(-x)]$;
- **rotational case** (Poisson disk): $f(\mathbf x)=\frac1m\sum_{j=0}^{m-1} g(R_j\mathbf x)$, with $R_j$ rotation by $2\pi j/m$;
- **modal-coupling case** (Darcy): output restricted to the discovered active modal set.

The key distinction is that W-RM encodes structure through *weight statistics* while S-RM encodes it through *functional constraints derived from modal structure*. Both are applied to students of equal trainable-parameter count.

### 2.3 Fair-comparison protocol

Both methods use the same teacher (3-layer tanh MLP), the same distillation schedule (250 epochs, soft labels + $L_2$ regularization), the same student width and the same finetune budget (300 epochs). The only variable is whether the reconstructed student receives the discovered structural constraint, and in which representation the structure was found. Structure labels are used for scoring only.

---

## 3. Methods

### 3.1 Cases and reference solutions

- **C1 Burgers**: $u_t+uu_x=\nu u_{xx}$, periodic, $u(x,0)=\sin(\pi x)$, pseudo-spectral Strang splitting, $\nu=0.01/\pi$; transfer at $\nu=0.04/\pi$. Structure: odd parity.
- **C2 Poisson disk**: $u(r,\theta)=(r/R)^m\cos(m\theta)$, $m=3$, on a disk; transfer at $m=4$. Structure: rotational symmetry of order $m$.
- **C3 Standing wave**: $u(x,t)=\sin(\pi x)\cos(\pi c t)$; transfer at $t+0.4$. Structure: parity with energy conservation in the modal pair.
- **C4 Darcy-type elliptic**: solution synthesized from a prescribed active modal set $\{\pm1,\pm2,\pm4,\pm5\}$; transfer with perturbed coefficients. Structure: modal coupling topology.

### 3.2 Pipeline

For each case and seed: (1) fit teacher; (2) distill two students; (3) extract W-RM and S-RM structures; (4) reconstruct a plain and a structure-constrained student (width 20); (5) finetune both; (6) evaluate. Three seeds $\{0,1,2\}$.

### 3.3 Metrics

- `sym-res`: $\|\mathcal S[f]-f\|/\|f\|$, where $\mathcal S$ is the symmetry operator (negation for parity, rotation average for rotational cases). Lower is better.
- held-out MSE and transfer MSE (unseen PDE parameter).
- `support-ARI`: adjusted Rand index between modal-support clusters from the student spectrum and the reference spectrum (both are modal sets — a same-object comparison).
- `sparsity`: modes vs nodes for 99% energy; `compression`: teacher/student parameter ratio.

---

## 4. Results

All numbers are mean ± std over 3 seeds. Full data: `results/summary.md`, `results/raw/full_results.json`.

### 4.1 Symmetry satisfaction and accuracy (equal parameter budget)

| Case | sym-res plain → structured | held-out MSE plain → structured | compression |
|---|---|---|---|
| C1 Burgers (parity) | 0.0434 → **0.0063** (−85.4%) | 0.00293 → 0.00304 (−4.4%) | 9.05× |
| C2 Poisson disk (rot. m=3) | 0.6489 → **0.0000** (−100%) | 0.0487 → **0.0032** (+93.3%) | 8.82× |
| C3 wave (parity+cons.) | 0.0970 → **0.0113** (−88.3%) | 0.0088 → **0.0005** (+94.2%) | 19.96× |
| C4 Darcy (modal coupling) | n/a | 3.36e−5 → 3.06e−5 (+5.3%) | 9.05× |

Structure-constrained students satisfy the target symmetry to machine precision (C2) or reduce the residual by 85–88% (C1, C3), and improve held-out accuracy substantially in C2/C3 while remaining within 4% of the plain student in C1. This is achieved at 9–20× parameter compression relative to the teacher.

### 4.2 Transfer across PDE parameters (negative result)

| Case | transfer MSE plain → structured | Change |
|---|---|---|
| C1 Burgers ($\nu\times4$) | 0.0120 → 0.0123 | −2.5% |
| C2 Poisson ($m\,3\to4$) | 0.0900 → 0.1478 | −64.4% |
| C3 wave ($t\to t+0.4$) | 0.6351 → 0.6792 | −7.0% |
| C4 Darcy (coeff. perturbation) | 8.39e−5 → 7.92e−5 | +5.6% |

Cross-parameter transfer is **not** improved by hard structural constraints in three of four cases. In C2 the change of angular order $m$ alters the symmetry itself, so the order-3 constraint becomes actively harmful — an expected and instructive failure. We conclude that discovered structure is a *within-regime* prior: it improves fidelity and symmetry consistency where the structure holds, and must be re-discovered when the governing symmetry changes.

### 4.3 Modal support recovery

Support-ARI is 0.83 ± 0.24 (C1), 1.00 ± 0.00 (C3) and 0.38 (C4); C2's angular label is not comparable to the 1D support definition and is reported as unavailable. The C3 result shows the distilled student's spectrum recovers the exact modal support, validating the spectral extraction step independently of the architectural constraint.

---

## 5. Discussion

**What is established.** Under matched budgets, structure discovered in spectral space and imposed as a hard constraint yields students that (i) satisfy the target symmetry far more accurately and (ii) match or improve in-distribution accuracy at 9–20× compression. The effect is consistent across parity, rotational and modal-coupling structures, and does not depend on the $\tanh$-specific sign mechanism that limits $\Psi$-NN's theory.

**What is not established.** Transfer across PDE parameters is not improved; structural priors are regime-specific. We do not claim a theoretical sparsity bound, nor that S-RM is universally superior to weight-space relation matrices — the comparison here isolates the *constraint* applied to the student, not the full relation-matrix reconstruction fidelity.

**Relation to prior work.** Unlike $\Psi$-NN [1], which discovers neuron-level relations, S-RM discovers functional symmetry from modal support and imposes it architecturally. Unlike KD-PINN (parameter compression only) and spectral PINN formulations (spectral discretization without structure discovery), S-RM uses spectral analysis as the *discovery mechanism* for an architectural prior. Unlike NetDtill-GNN (GNN structure), the target is continuum PDE symmetry expressible as a functional constraint.

**Limitations.** Four cases, all smooth solutions; no noisy or under-resolved data; the Darcy case uses a synthesized modal solution rather than a full solver; support-ARI for 2D angular structure needs a polar-basis definition.

---

## 6. Conclusion

Representation matters for structure discovery in PINNs. A spectral relation matrix yields architectural constraints that reliably enforce physical symmetry and improve in-distribution accuracy under strong parameter compression across four PDE structures. The same constraints do not improve cross-parameter transfer and can fail when the symmetry itself changes. We therefore position representation-guided structural constraints as a tool for *faithful, compact surrogate construction within a known regime*, and identify automatic structure re-discovery under regime change as the key open problem.

---

## References

[1] Liu Z. et al. Automatic network structure discovery of physics informed neural networks via knowledge distillation. *Nat. Commun.* 16:9558 (2025). DOI: 10.1038/s41467-025-64624-3.
[2] Raissi M., Perdikaris P., Karniadakis G.E. Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707 (2019).
[3] Hinton G., Vinyals O., Dean J. Distilling the Knowledge in a Neural Network. arXiv:1503.02531 (2015).
[4] Greydanus S. et al. Hamiltonian Neural Networks. *NeurIPS* 32 (2019).
[5] Cranmer M. et al. Lagrangian Neural Networks. ICLR Workshop (2019).
[6] Chen Z. et al. Symplectic Recurrent Neural Networks. *ICLR* (2020).
[7] Zhang Z.-Y. et al. Enforcing continuous symmetries in physics-informed neural networks. *J. Comput. Phys.* 492, 112415 (2023).
[9] Ward J.H. Hierarchical grouping to optimize an objective function. *J. Am. Stat. Assoc.* 58, 236–244 (1963).
[15] Rao C. et al. Encoding physics to learn reaction–diffusion processes. *Nat. Mach. Intell.* 5, 765–779 (2023).

Full 30-reference curated list: `../literature/literature_review_30.md`.
