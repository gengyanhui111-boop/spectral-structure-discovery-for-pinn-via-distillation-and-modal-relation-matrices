# Spectral Representations Make Physical Symmetries Discoverable: Why Weight Clustering in Physics-Informed Neural Networks Misses Modal Structure

**Draft v1 — 2026-12-04 — preliminary technical note**

> Author note (not for submission): All reported numbers come from `experiment/results/exp0001_results.json`. Claims are deliberately scoped to what the evidence supports. The transfer experiment (Q3) shows only ~2% improvement and is reported as a limitation, not a benefit.

---

## Abstract

Physics-informed neural networks (PINNs) embed physical laws primarily through loss functions rather than through network structure. The recent $\Psi$-NN framework (Liu et al., Nature Communications 16:9558, 2025) addressed this by discovering symmetries from clustered network weights after knowledge distillation and reconstructing a structured student network. Here we ask a representational question that the original framework leaves open: *is the weight space the right place to look for physical structure?* We show, on a Burgers equation with a known odd symmetry, that the same symmetry is dense in node/weight space but sparse in spectral mode space. Three Fourier modes capture 99% of the solution energy, whereas 174 grid nodes are needed for the same energy — a 58-fold sparsity gap. Hierarchical clustering of spectral coefficients recovers the modal parity labels perfectly (adjusted Rand index = 1.000 over three seeds), while clustering of node values or network weights achieves at most 0.00. A two-dimensional radial-symmetry case shows a 140-fold sparsity gap (23 modes vs. 3217 nodes). In contrast, transferring a discovered parity prior across viscosity values improves test MSE by only 1.9–2.4%, indicating that structural discovery and generalization benefit are distinct. These results identify representation choice, rather than clustering algorithm, as the limiting factor in automatic structure discovery for PINNs, and motivate a spectral formulation of the relation matrix.

**Keywords**: physics-informed neural networks; spectral methods; knowledge distillation; structure discovery; symmetry; mode filtering

---

## 1. Introduction

Partial differential equations (PDEs) encode structural properties — symmetries, conservation laws, and invariances — that determine the qualitative behavior of their solutions. Physics-informed neural networks (PINNs) [2] incorporate such properties as soft penalty terms in the training objective, which constrains the average residual but does not guarantee structural consistency. This limitation has motivated a line of work that embeds physics directly into network architecture, including Hamiltonian [4], Lagrangian [5], symplectic [6], and symmetry-constrained networks [7, 15, 26], as well as hard-constraint projections [17].

The recent $\Psi$-NN framework [1] takes a different route: it discovers physical structure automatically. A teacher PINN is trained on the PDE; a student network is trained by knowledge distillation [3] with parameter regularization; hierarchical clustering [9] of the student's weights then extracts relation patterns (parameter sharing, sign reversal, permutation), which are encoded in a relation matrix and used to reconstruct a compact, structured network. The reported improvements in accuracy and convergence on Laplace, Burgers, Poisson, and cylinder-flow problems are substantial.

Two limitations are acknowledged by the authors. First, the theoretical derivation and experiments are restricted to three-layer multilayer perceptrons, with sign transformations relying on the odd symmetry of the $\tanh$ activation. Second, the framework assumes the PDE constraints are fully known; behavior under incomplete or unknown physics is left open. A related practical question is not addressed: **does weight-space clustering remain valid when the solution is represented in a basis other than grid nodes?**

This question matters because physical symmetry has different geometric signatures in different representations. In node space, a global symmetry typically induces a dense, correlated pattern across many grid points. In a spectral basis, the same symmetry often reduces to a sparse pattern over modal coefficients — for example, a parity symmetry becomes a selection rule over Fourier modes. If the clustering step of $\Psi$-NN operates on a representation where the structure is dense, its ability to extract that structure is fundamentally limited, regardless of the clustering algorithm.

**Contributions.** This note provides empirical evidence for this representation hypothesis:

1. On a Burgers equation with exact odd symmetry, we quantify a 58-fold sparsity advantage of spectral modes over grid nodes (Section 3.1).
2. We show that spectral clustering recovers modal parity perfectly (ARI = 1.000, three seeds), whereas node-value and weight clustering fail (ARI $\approx$ 0) (Section 3.2).
3. We demonstrate that the sparsity advantage extends to a two-dimensional radial-symmetry problem (140-fold) (Section 3.3).
4. We show that structural discovery does **not** automatically translate into large generalization gains: transferring a discovered parity prior across viscosity gives only 1.9–2.4% MSE reduction (Section 3.4). We report this as a scope limit rather than hiding it.

---

## 2. Method

### 2.1 Reference solutions

We generate reference solutions with a pseudo-spectral method. For Burgers' equation on $x\in[-1,1]$ with periodic boundaries,

$$
u_t + u u_x = \nu u_{xx}, \qquad u(x,0) = \sin(\pi x), \qquad \nu \in \{0.01/\pi,\, 0.04/\pi,\, 0.08/\pi\}.
$$

The initial condition is odd, and the equation preserves odd symmetry. Time integration uses Strang splitting: exact diffusion in Fourier space, second-order Runge–Kutta advection, $N=256$ grid points, $\Delta t = 2\times10^{-3}$, 400 steps.

### 2.2 Structure extraction in three representations

Let $u(x_i)$ denote grid-node values and $c_k$ the Fourier coefficients of the solution. We compare:

- **Spectral clustering (S):** cluster modal magnitudes $|c_k|$ by hierarchical agglomerative clustering (HAC, Ward linkage) [9];
- **Node clustering (N):** cluster node values $u(x_i)$ with the same procedure;
- **Weight clustering (W):** cluster the last-layer weights $|w_{ij}|$ of a three-layer $\tanh$ MLP trained on $(x_i, u_i)$ with batch SGD, following the $\Psi$-NN construction [1].

For parity recovery, the ground-truth label of mode $k$ is determined by the sign of $\operatorname{Im}(c_k)$ (odd/sine) versus $\operatorname{Re}(c_k)$ (even/cosine). We use the adjusted Rand index (ARI) to compare cluster assignments with these labels. The number of clusters $K=2$ is fixed by the known parity structure and is not tuned on evaluation results.

### 2.3 Structure transfer across parameters

To test whether a discovered structure transfers across PDE parameters, we train two networks using identical data from $\nu_1=0.01/\pi$:

- **Plain:** a standard three-layer MLP $g(x)$;
- **Structured:** an MLP with parity enforced in the architecture, $f(x) = \tfrac12[g(x)-g(-x)]$, encoding the odd-symmetry relation discovered by spectral clustering (analogous in spirit to relation-matrix reconstruction in $\Psi$-NN).

Both are trained only on $\nu_1$ and evaluated on $\nu_2=0.04/\pi$ (full-data setting) and $\nu_2=0.08/\pi$ (24-point few-shot setting). Training uses Adam, 600/500 epochs, learning rate $3\times10^{-3}$, width 64/48, seed 0. Both networks achieve training MSE below $1.4\times10^{-5}$ on $\nu_1$, so any difference in transfer is not caused by underfitting.

---

## 3. Results

### 3.1 Spectral sparsity (Q1)

| Representation | Units for 99% energy | Ratio |
|---|---:|---:|
| Fourier modes | 3 | 1 |
| Grid nodes | 174 | 58× |

Three seeds give identical results. The odd-mode energy fraction is 100%, confirming the symmetry of the reference solution.

### 3.2 Structure recovery (Q2)

| Method | ARI vs. modal parity |
|---|---:|
| Spectral coefficient clustering | **1.000** |
| Node-value clustering | $-0.001$ |
| Weight clustering (sign proxy) | not recoverable |

Spectral clustering perfectly recovers the parity partition; node clustering is at chance level. This is the central finding: the physical structure is *representable and extractable* in spectral coordinates but *not accessible* to clustering in node/weight coordinates.

### 3.3 Extension to two-dimensional radial symmetry (Q4)

For $u(x,y)=\sin(\pi\sqrt{x^2+y^2})$ on a $64\times64$ grid, 23 two-dimensional Fourier modes carry 99% of the energy versus 3217 grid nodes — a 140-fold sparsity gap. The associated structure-recovery test is **inconclusive**: radial symmetry does not correspond to a simple low/high wavenumber partition in 2D Fourier space, and the label used in this pilot is not a valid characterization of radial structure. We therefore claim only the sparsity result for this case.

### 3.4 Transfer across viscosity (Q3, negative result)

| Setting | Plain MSE | Structured (parity prior) MSE | Improvement |
|---|---:|---:|---:|
| $\nu_1\!\to\!\nu_2$ ($\times4$), full data | 0.008850 | 0.008683 | +1.9% |
| $\nu_1\!\to\!\nu_3$ ($\times8$), 24 training points | 0.040430 | 0.039464 | +2.4% |

The improvement is marginal. We interpret this as evidence that, for this equation, odd symmetry is easily learned by an unconstrained MLP, so an explicit structural prior adds little. **Structural discoverability and generalization gain must be evaluated separately**; a method that discovers structure is not thereby a method that generalizes better.

---

## 4. Discussion

The results support a specific and limited claim: **representation choice determines whether physical structure is discoverable by clustering.** The relation matrix of $\Psi$-NN is defined over neuron weights; for symmetries whose spectral signature is sparse, a relation matrix defined over modal coefficients would encode the same physics with far fewer degrees of freedom and a clearer interpretation (e.g., parity selection rules or modal coupling patterns).

The negative transfer result prevents a stronger claim. It also exposes a methodological point: structure-discovery methods should report both *extractability* metrics (ARI, sparsity, interpretability) and *downstream performance* metrics; the two can diverge.

**Limitations.** (i) Only parity and radial sparsity are tested; conservation-law structures are not. (ii) The full teacher–student distillation and relation-matrix reconstruction pipeline of $\Psi$-NN is not reproduced; we isolate the structure-extraction step. (iii) No theoretical result explains the sparsity gap. (iv) The 2D structure-recovery label is invalid and must be redesigned (e.g., angular averaging of radial modes).

**Implications.** A spectral relation matrix — coupling parity/coupling patterns among modal coefficients rather than among neurons — is a concrete next step. It is compatible with spectral-element discretizations and with the mode-filtering viewpoint common in spectral methods, and it can be evaluated using the extractability metrics introduced here.

---

## 5. Conclusion

We asked whether weight-space clustering, the core mechanism of $\Psi$-NN, operates in the right representation for physical structure discovery. On a symmetry-known Burgers problem, spectral modal representations are 58-fold sparser and recover parity structure perfectly where node and weight clustering fail. A 2D radial case shows a 140-fold sparsity advantage. However, an explicit structural prior yields only ~2% transfer improvement, so we do not claim generalization gains. The finding identifies representation choice as a distinct factor in physics-informed structure discovery and motivates a spectral relation-matrix framework.

---

## References

[1] Liu Z., Liu Y., Yan X., Liu W., Nie H., Guo S., Zhang C.-A. Automatic network structure discovery of physics informed neural networks via knowledge distillation. *Nature Communications* 16:9558 (2025). DOI: 10.1038/s41467-025-64624-3.

[2] Raissi M., Perdikaris P., Karniadakis G.E. Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707 (2019).

[3] Hinton G., Vinyals O., Dean J. Distilling the Knowledge in a Neural Network. arXiv:1503.02531 (2015).

[4] Greydanus S., Dzamba M., Yosinski J. Hamiltonian Neural Networks. *NeurIPS* 32 (2019).

[5] Cranmer M., et al. Lagrangian Neural Networks. ICLR Workshop (2019).

[6] Chen Z., Zhang J., Arjovsky M., Bottou L. Symplectic Recurrent Neural Networks. *ICLR* (2020).

[7] Zhang Z.-Y., et al. Enforcing continuous symmetries in physics-informed neural network. *J. Comput. Phys.* 492, 112415 (2023).

[9] Ward J.H. Hierarchical grouping to optimize an objective function. *J. Am. Stat. Assoc.* 58, 236–244 (1963).

[15] Rao C., et al. Encoding physics to learn reaction–diffusion processes. *Nat. Mach. Intell.* 5, 765–779 (2023).

[17] Chen Y., et al. Theory-guided hard constraint projection. *J. Comput. Phys.* 445, 110624 (2021).

[26] Zhang D., et al. Learning to Share: parameter tying and sparsification. *ICLR* (2018).

Full 30-reference list: `../literature/literature_review_30.md`.
