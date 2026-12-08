# Spectral Structure as an Architectural Constraint for Physics-Informed Networks: A Full-Pipeline Study Across Four PDEs

---

## Abstract

The $\Psi$-NN framework (Liu et al., *Nature Communications* 16:9558, 2025) discovers physical structure in physics-informed neural networks (PINNs) by clustering distilled network weights and reconstructing a compact structured student. We ask whether the *representation* in which structure is sought matters more than the clustering mechanism itself, and whether the distillation step is actually necessary. We present SpeRM (Spectral Relation Matrix), a full-pipeline counterpart in which the discovered structure is expressed in spectral modal space and imposed as a hard architectural constraint. Both SpeRM and a $\Psi$-NN-style weight-relation baseline share the same teacher, distillation schedule, and finetuning budget across four PDEs: Burgers (odd parity), Poisson on a disk (rotational symmetry of order 3), a standing wave (parity with energy conservation), and a **real 2D Darcy problem solved by spectral elements** (180-degree rotational symmetry of the numerical pressure). With identical parameter budgets, structure-constrained students reduce the symmetry-residual functional by 85–100% on all four cases and improve held-out accuracy by up to 94%, while retaining 9–20× parameter compression. However, cross-parameter transfer is *not* systematically improved (−64% to +2%). A fair distillation ablation — equal-width, equal-budget direct supervision versus distillation — shows distillation improves the extracted structure signature by only 0–10% in three cases and **degrades it by 113% on the real Darcy case**. A four-level SEM p-refinement study (N=5→11, pressure L2 error 2.0×10⁻³→1.5×10⁻⁹) confirms that the structural result is not a single-mesh artifact: the structured student satisfies the rotational constraint to round-off and beats the plain student in held-out MSE at every resolution, while the distillation effect remains unstable in sign across seeds. These results identify representation-guided architectural constraints as a reliable mechanism for *enforcing known structure*, but show that neither the constraint nor the distillation step is a substitute for generalization.

**Keywords**: physics-informed neural networks; spectral element method; knowledge distillation; structural priors; symmetry; model compression; resolution study

---

## 1. Introduction

Physical PDEs encode symmetries and conservation laws that determine solution structure. Standard PINNs [2] encode these through soft loss penalties, which constrain the average residual but do not guarantee structural consistency. An established remedy is to embed physics directly into the architecture — Hamiltonian [4], Lagrangian [5], symplectic [6], and symmetry-constrained networks [7,15] — but these require the structure to be known in advance.

The $\Psi$-NN framework [1] removed this requirement by *discovering* structure: a teacher PINN is distilled into a student with parameter regularization; hierarchical clustering [9] of student weights yields a relation matrix encoding parameter sharing, sign reversal and permutation; a compact structured student is reconstructed. Reported gains on Laplace, Burgers, Poisson and cylinder-flow problems are substantial.

Two questions remain open. First, $\Psi$-NN's theory and experiments cover three-layer MLPs with $\tanh$ (sign transformations rely on its odd symmetry); extensions to rotational or modal-coupling structures are not established. Second, and more fundamental: **is weight space the right representation in which to seek physical structure, and is the distillation step itself essential?** A global symmetry induces a dense correlated pattern in node/weight space but often a sparse selection rule in a spectral basis. Architecture-constrained discovery should therefore be representation-dependent, and the role of distillation must be isolated against an equal-capacity control.

We address this with a controlled full-pipeline study. Our contributions:

1. A complete teacher→distill→extract→reconstruct→finetune implementation for both a $\Psi$-NN-style weight-relation baseline (W-RM) and the proposed spectral-relation method (S-RM), with identical teacher, budgets and student sizes (Section 3).
2. Four PDE cases spanning parity, rotational symmetry, parity-plus-conservation, and a **real spectral-element Darcy solve** (Section 3.1).
3. A rigorous metric suite that avoids the length-alignment artifact of preliminary reports: functional symmetry residual, held-out and transfer MSE, modal-support recovery (same-object ARI), sparsity and compression (Section 3.3).
4. A **fair distillation ablation** isolating the distillation step against an equal-width, equal-budget directly supervised student (Section 4.3).
5. A **SEM resolution study** that separates discretization error of the reference PDE solution from the structural gain of the student (Section 4.5).
6. Evidence that structural constraints reliably improve symmetry satisfaction and in-distribution accuracy under equal parameter budgets, but do **not** systematically improve cross-parameter transfer, and that distillation is **not** uniformly beneficial — a boundary we state explicitly rather than conceal.

---

## 2. Relation matrix: weight space vs spectral space

### 2.1 Baseline: weight relation matrix (W-RM)

Following $\Psi$-NN [1], the relation matrix is built from the absolute values of the distilled student's last-layer weights, $|w_{ij}|$, clustered by hierarchical agglomerative clustering (HAC, Ward linkage). Reconstructed students tie or share weights according to the extracted relation groups.

### 2.2 Proposed: spectral relation matrix (S-RM)

Let the distilled student produce $\hat u(x)$ on a reference grid and let $\hat c_k$ be its Fourier coefficients. The spectral relation matrix is extracted from the modal magnitudes $|\hat c_k|$ and identifies the *active modal support*: the subset of modes carrying solution energy. The discovered structure is imposed as a hard architectural constraint:

- **parity cases** (Burgers, wave): $f(x)=\tfrac12[g(x)-g(-x)]$;
- **rotational cases** (Poisson disk, Darcy): $f(\mathbf x)=\frac1m\sum_{j=0}^{m-1} g(R_j\mathbf x)$, with $R_j$ rotation by $2\pi j/m$ and $m=3$ (Poisson) or $m=2$ (Darcy).

The key distinction is that W-RM encodes structure through *weight statistics* while S-RM encodes it through *functional constraints derived from modal structure*. Both are applied to students of equal trainable-parameter count.

### 2.3 Fair-comparison protocol

Both methods use the same teacher (3-layer tanh MLP), the same distillation schedule (250 epochs, soft labels + $L_2$ regularization), the same student width and the same finetune budget (300 epochs). The only variable is whether the reconstructed student receives the discovered structural constraint, and in which representation the structure was found. Structure labels are used for scoring only.

---

## 3. Methods

### 3.1 Cases and reference solutions

- **C1 Burgers**: $u_t+uu_x=\nu u_{xx}$, periodic, $u(x,0)=\sin(\pi x)$, pseudo-spectral Strang splitting, $\nu=0.01/\pi$; transfer at $\nu=0.04/\pi$. Structure: odd parity.
- **C2 Poisson disk**: $u(r,\theta)=(r/R)^m\cos(m\theta)$, $m=3$, on a disk; transfer at $m=4$. Structure: rotational symmetry of order $m$.
- **C3 Standing wave**: $u(x,t)=\sin(\pi x)\cos(\pi c t)$; transfer at $t+0.4$. Structure: parity with energy conservation in the modal pair.
- **C4 Real SEM Darcy**: the 2D time-dependent Darcy system $\alpha\mathbf u_t+\alpha\mathbf u+\nabla p=\mathbf f$, $\nabla\!\cdot\!\mathbf u=0$, $\mathbf u\!\cdot\!\mathbf n=0$ on $[0,1]^2$ is solved with a spectral element method (GLL basis, polynomial degree $N=7$ in a single element, implicit Euler, direct saddle-point solve). The manufactured pressure is $p=\cos(\pi x)\cos(\pi y)e^{-t}$; the **discrete numerical pressure** is the regression target (L2 error $3.1\times10^{-5}$), not a synthesized field. Coordinates are shifted to $X=2x-1,\,Y=2y-1$ so the symmetry center is the origin and $p=\sin(\pi X/2)\sin(\pi Y/2)$ is invariant under 180-degree rotation ($m=2$). The $7\times7=49$ GLL pressure nodes are split 29/20 into training and held-out sets; transfer uses the same solve at $t=0.8$ (identical structure, decayed amplitude). The GLL discretization follows the spectral-element formulation analyzed in [16]; our implementation solves the coupled velocity–pressure system directly rather than using the penalty decoupling of [16]. Resolution dependence is examined separately in Section 4.5 ($N=5,7,9,11$).

### 3.2 Pipeline

For each case and seed: (1) fit teacher; (2) distill student; (3) extract W-RM and S-RM structures; (4) reconstruct a plain and a structure-constrained student (width 20); (5) finetune both; (6) evaluate. Three seeds $\{0,1,2\}$.

### 3.3 Metrics

- `sym-res`: $\|\mathcal S[f]-f\|/\|f\|$, where $\mathcal S$ is the symmetry operator (negation for parity, rotation average for rotational cases). Lower is better.
- held-out MSE and transfer MSE (unseen PDE parameter).
- `support-ARI`: adjusted Rand index between modal-support clusters from the student spectrum and the reference spectrum (both are modal sets — a same-object comparison).
- `sparsity`: modes vs nodes for 99% energy; `compression`: teacher/student parameter ratio.

### 3.4 Resolution protocol for C4

The copied SEM solver assembles one spectral element; refinement is therefore in polynomial degree $N$ (p-refinement), with $N=5,7,9,11$ producing $25,49,81,121$ pressure degrees of freedom. For each $N$ we record (i) the pressure and velocity L2 errors of the discrete solve at $t=0.4$, (ii) the discrete rotational residual $\|P-P_{\pi}\|/\|P\|$ of the numerical pressure field, and (iii) the complete student pipeline with the same three seeds and unchanged budgets. This separates the accuracy of the PDE reference from the robustness of the architectural constraint.

---

## 4. Results

All numbers are mean ± std over 3 seeds.

### 4.1 Symmetry satisfaction and accuracy (equal parameter budget)

| Case | sym-res plain → structured | held-out MSE plain → structured | compression |
|---|---|---|---|
| C1 Burgers (parity) | 0.0434 → **0.0063** (−85.4%) | 0.0029 → 0.0030 (−4.4%) | 9.05× |
| C2 Poisson disk (rot. m=3) | 0.6489 → **0.0000** (−100%) | 0.0487 → **0.0032** (+93.3%) | 8.82× |
| C3 wave (parity+cons.) | 0.0970 → **0.0113** (−88.3%) | 0.0088 → **0.0005** (+94.2%) | 19.96× |
| C4 real SEM Darcy (rot. m=2) | 0.1037 → **0.0000** (−100%) | 0.0013 → **0.0002** (+81.0%) | 8.82× |

Structure-constrained students satisfy the target symmetry to machine precision (C2, C4) or reduce the residual by 85–88% (C1, C3), and improve held-out accuracy substantially in C2/C3/C4 while remaining within 4% of the plain student in C1. This is achieved at 9–20× parameter compression relative to the teacher. **C4 is the key result**: the gain is obtained on the discrete solution of an actual PDE solve, not a constructed field. Figure 1 shows the paired per-seed changes behind these averages.

![Figure 1. Structural-constraint effect across four PDEs](../Figure/Data/FIG-0001_结构约束主结果/exports/fig1_structure_effect.png)

**Figure 1. Effect of the discovered structural constraint under matched budgets.** (A) Per-seed reduction in the functional symmetry residual, $100(1-r_{\mathrm{struct}}/r_{\mathrm{plain}})$, for each PDE case. (B) Held-out mean-squared error of the plain and structure-constrained students evaluated on the same held-out nodes; the vertical axis is logarithmic. In both panels, small points are individual seeds ($n=3$), the short horizontal mark is the seed mean, and thin grey lines connect paired seeds in (B). Open grey circles denote the plain student; filled blue squares denote the structure-constrained student. The constraint lowers the symmetry residual in all four cases; held-out accuracy improves in C2–C4 and changes by less than 5% in C1. Numerical values are reported in the tables and in the accompanying data file.

### 4.2 Transfer across PDE parameters (negative result)

| Case | transfer MSE plain → structured | Change |
|---|---|---|
| C1 Burgers ($\nu\times4$) | 0.0120 → 0.0123 | −2.5% |
| C2 Poisson ($m\,3\to4$) | 0.0900 → 0.1478 | −64.4% |
| C3 wave ($t\to t+0.4$) | 0.6351 → 0.6792 | −7.0% |
| C4 SEM Darcy ($t=0.4\to0.8$) | 0.0287 → 0.0282 | +1.7% |

Cross-parameter transfer is **not** systematically improved by hard structural constraints in three of four cases. In C2 the change of angular order $m$ alters the symmetry itself, so the order-3 constraint becomes actively harmful — an expected and instructive failure. We conclude that discovered structure is a *within-regime* prior: it improves fidelity and symmetry consistency where the structure holds, and must be re-discovered when the governing symmetry changes. The sole mild positive (C4, +1.7%) is consistent with the fact that the symmetry (m=2) is unchanged and only the amplitude decays.

### 4.3 Ablation: is the distillation step necessary?

To isolate distillation from student capacity and training budget, we train a control student of **identical width (32) and identical budget (250 epochs) directly on the true labels**, without a teacher. The same structure extraction is applied to the distilled student and to this control.

| Case | support ARI (direct → distilled) | sym residual (direct → distilled) | distill gain |
|---|---|---|---|
| C1 Burgers | 0.829 → 0.829 | 0.0602 → 0.0545 | +10.1% |
| C2 Poisson | n/a | 0.7197 → 0.6513 | +9.0% |
| C3 wave | 1.000 → 1.000 | 0.1485 → 0.1464 | +0.4% |
| C4 SEM Darcy | n/a | 0.0721 → 0.1107 | **−113.2%** |

The result is **mixed and case-dependent**. On Burgers and Poisson, distillation yields a modest 9–10% cleaner symmetry signature; on the standing wave the two are indistinguishable; on the real Darcy case distillation *degrades* the symmetry signature by more than a factor of two. A plausible mechanism is that on the sparse 29-node Darcy training set, soft labels from a teacher that already has low but non-zero symmetry error transmit that error to the student, whereas direct supervision on the true discrete pressure lets the student fit the symmetric target more closely. We therefore **do not claim that distillation is generally necessary for structure extraction**; its value appears regime-dependent and should be measured, not assumed. Support ARI is identical between direct and distilled students in C1/C3, indicating that modal-support discovery itself does not require distillation in these cases. Figure 2 plots the paired residuals and gains, including the negative Darcy seeds.

![Figure 2. Fair distillation ablation](../Figure/Data/FIG-0002_蒸馏消融/exports/fig2_distillation_ablation.png)

**Figure 2. Fair distillation ablation.** The control student has the same width (32) and the same training budget (250 epochs) as the distilled student but is supervised directly on the true labels; both use the same teacher-derived distillation schedule where applicable. (A) Functional symmetry residual of the direct and distilled students (logarithmic vertical axis). (B) Paired distillation gain, $100(1-r_{\mathrm{distilled}}/r_{\mathrm{direct}})$; the zero line marks no gain and positive values favor distillation. Small points are individual seeds ($n=3$); the short horizontal mark is the seed mean. Open grey circles denote direct supervision; filled blue squares denote distillation. The sign of the gain is case-dependent: modest positive gains occur in C1–C3, whereas C4 shows a negative mean with large seed variance. Numerical values are in Section 4.3 of the manuscript.

### 4.4 Modal support recovery

Support-ARI is 0.83 ± 0.24 (C1), 1.00 ± 0.00 (C3); C2's angular label and C4's radial label are not comparable to the 1D support definition and are reported as unavailable. The C3 result shows the distilled student's spectrum recovers the exact modal support, validating the spectral extraction step independently of the architectural constraint.

### 4.5 Resolution convergence of the C4 result

**Solver reference.** Refining the single spectral element from $N=5$ to $N=11$ reduces the pressure L2 error by roughly six orders of magnitude while the discrete 180-degree rotational residual of the numerical pressure stays at round-off level.

| $N$ | pressure DOF | $p$-L2 | $u$-L2 | discrete rot2 residual |
|---:|---:|---:|---:|---:|
| 5 | 25 | 2.047×10⁻³ | 2.474×10⁻³ | 1.02×10⁻¹⁵ |
| 7 | 49 | 3.102×10⁻⁵ | 3.224×10⁻⁴ | 4.94×10⁻¹⁶ |
| 9 | 81 | 2.673×10⁻⁷ | 3.204×10⁻⁴ | 1.04×10⁻¹⁵ |
| 11 | 121 | 1.500×10⁻⁹ | 3.204×10⁻⁴ | 1.41×10⁻¹⁵ |

The plateau of the velocity error at ≈3.2×10⁻⁴ for $N\ge7$ is the implicit-Euler time-discretization error at $\Delta t=0.1$; it does not enter the regression target, which is pressure only.

**Structural gain.** The full pipeline is rerun at every resolution with seeds $\{0,1,2\}$ and unchanged budgets.

| $N$ | training nodes | sym-res plain | sym-res structured | held-out MSE plain | held-out MSE structured | distill gain |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 15 | 0.2131 ± 0.1234 | **0.0000 ± 0.0000** | 0.0088 ± 0.0029 | **0.0021 ± 0.0026** | −62.6 ± 59.5% |
| 7 | 29 | 0.1037 ± 0.0262 | **0.0000 ± 0.0000** | 0.0013 ± 0.0003 | **0.0002 ± 0.0001** | −113.2 ± 127.8% |
| 9 | 48 | 0.0878 ± 0.0144 | **0.0000 ± 0.0000** | 0.0010 ± 0.0005 | **0.0001 ± 0.0000** | −23.4 ± 42.0% |
| 11 | 72 | 0.0824 ± 0.0283 | **0.0000 ± 0.0000** | 0.0009 ± 0.0004 | **0.0002 ± 0.0000** | −28.5 ± 28.5% |

The structural constraint is *resolution-independent*: the constrained student attains zero rotational residual at all four levels, and its held-out MSE is lower than the plain student's at every level. The plain student's residual decreases with $N$ (0.213→0.082) because denser GLL sampling makes the symmetry easier to learn from data alone; this is expected and does not weaken the constraint's role. The distillation gain, by contrast, is negative in mean at every resolution but has large variance and mixed per-seed signs, so the $N=7$ value reported in Section 4.3 should not be read as a resolution-specific optimum. Overall, the resolution study removes "single-mesh artifact" as an explanation of the C4 result while reinforcing the case-dependent conclusion about distillation. Figure 3 plots both the solver convergence and the student metrics across resolutions.

![Figure 3. SEM resolution study for the Darcy case](../Figure/Data/FIG-0003_SEM分辨率收敛/exports/fig3_sem_resolution.png)

**Figure 3. SEM resolution study for the Darcy case.** (A) Pressure and velocity $L_2$ errors of the discrete spectral-element solution at $t=0.4$ versus polynomial degree $N$ (one spectral element on $[0,1]^2$, implicit Euler with $\Delta t=0.1$); the error axis is logarithmic. The velocity error plateaus at the time-discretization level for $N\ge7$; pressure is the only regression target. (B) Rotational residual of the plain and structure-constrained students versus $N$ (linear vertical axis; zero residuals are plotted at zero). (C) Held-out mean-squared error versus $N$ (logarithmic vertical axis). Small points are individual seeds ($n=3$ per resolution); lines connect the seed means. Open grey circles denote the plain student; filled blue squares denote the structure-constrained student. The constrained student keeps zero rotational residual and lower held-out error at every resolution. Numerical values are reported in the tables and in the accompanying data file.

---

## 5. Discussion

**What is established.** Under matched budgets, structure discovered in spectral space and imposed as a hard constraint yields students that (i) satisfy the target symmetry far more accurately and (ii) match or improve in-distribution accuracy at 9–20× compression. The effect is consistent across parity, rotational and modal-coupling structures, including on the discrete pressure of a real spectral-element Darcy solve, and does not depend on the $\tanh$-specific sign mechanism that limits $\Psi$-NN's theory. The C4 effect persists across four SEM resolutions.

**What is not established.** Transfer across PDE parameters is not improved; structural priors are regime-specific. Distillation is not uniformly beneficial (Section 4.3, Section 4.5). We do not claim a theoretical sparsity bound, nor that S-RM is universally superior to weight-space relation matrices — the comparison here isolates the *constraint* applied to the student, not the full relation-matrix reconstruction fidelity.

**Relation to prior work.** Unlike $\Psi$-NN [1], which discovers neuron-level relations, S-RM discovers functional symmetry from modal support and imposes it architecturally. Unlike KD-PINN (parameter compression only) and spectral PINN formulations (spectral discretization without structure discovery), S-RM uses spectral analysis as the *discovery mechanism* for an architectural prior. Unlike NetDtill-GNN (GNN structure), the target is continuum PDE symmetry expressible as a functional constraint. Our distillation ablation directly tests a central premise of $\Psi$-NN and finds it case-dependent.

**Limitations.** Four cases, all smooth solutions; no noisy or under-resolved data; support-ARI for 2D structures needs a polar-basis definition. For C4 we studied p-refinement within a single spectral element and one manufactured solution; h-refinement with multiple coupled elements, other forcing terms and noisy pressure data remain to be tested. Three seeds give only descriptive variability, not a significance test.

---

## 6. Conclusion

Representation matters for structure discovery in PINNs. A spectral relation matrix yields architectural constraints that reliably enforce physical symmetry and improve in-distribution accuracy under strong parameter compression across four PDE structures — including a real spectral-element Darcy solution whose result survives a four-level resolution study. The same constraints do not improve cross-parameter transfer, and the distillation step that precedes discovery is not uniformly beneficial. We therefore position representation-guided structural constraints as a tool for *faithful, compact surrogate construction within a known regime*, and identify automatic structure re-discovery under regime change and the conditions under which distillation helps as the key open problems.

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
[16] Chorfi N., Abdelwahed M., Ouertani H. The Penalty resolution of the spectral element discretization of the time dependent Darcy equations. *Boundary Value Problems* 2025, Article no. 192 (2025). DOI: 10.1186/s13661-025-02204-6.
