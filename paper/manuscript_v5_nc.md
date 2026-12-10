# Representation, not clustering, governs automatic structure discovery in neural PDE solvers

---

## Abstract

Physics-informed neural networks encode physical laws through loss functions that constrain average residuals but cannot guarantee structural fidelity. Automatically discovering and hard-wiring physical structure could remove this limitation, yet two questions remain: does the representation in which structure is sought matter more than the clustering mechanism, and is distillation essential? We answer both with a controlled, full-pipeline comparison across five partial differential equations, including a two-dimensional Darcy problem driven by an independent physical source whose pressure has no closed-form solution. Structure discovered in spectral modal space and imposed as a hard architectural constraint suppresses symmetry residuals by 86--100% and improves held-out accuracy at 9--20$\times$ compression. In head-to-head tests, a weight-tying counterpart fails to induce the target symmetry in all cases, identifying representation --- not clustering --- as decisive. Spectral purity reaches 0.99 for parity symmetries, whereas weight-space antipodal pairing stays near 0.4, explaining why a sparse modal rule is recoverable while dense weight correlations are not. The constraint is a within-regime prior: it does not improve cross-parameter transfer, and equal-budget distillation can degrade the discovered structure. These results establish representation-guided constraints as a route to compact, symmetry-faithful surrogates and delineate when automatic discovery succeeds.

**Keywords**: physics-informed neural networks; spectral element method; knowledge distillation; structural priors; symmetry; model compression; resolution study

---

## 1. Introduction

Complex systems are governed by high-dimensional, nonlinear partial differential equations (PDEs) whose solutions exhibit structural features such as symmetries and conservation laws. Classical numerical methods — finite elements [1], meshless schemes [1] and spectral techniques [2] — have advanced physical modeling for decades, but remain costly in high-dimensional parameter spaces and inverse problems, and exploit the underlying structure of the system only implicitly. Physics-informed neural networks (PINNs) [3,4] offer a mesh-free alternative by embedding physical laws through loss functions, giving them flexibility and scalability [5,6]. Yet most PINN formulations encode physics externally: the loss penalizes the *average* inconsistency with the governing equation, which does not guarantee that predictions obey the relevant conservation law or symmetry [4,7]. This limitation matters most precisely where structural fidelity is the objective.

Two strategies have been pursued to close this gap. The first embeds constraints in the output or loss — Hamiltonian [8], Lagrangian [9], symplectic [10], automatic symmetry discovery [11], and continuous-symmetry and hard-constraint projections [12,13,14] — but these still enforce structure only approximately or require it to be specified. The second builds physics into the network *architecture* itself, as in constrained networks for reaction--diffusion systems [15] and lattice symmetries [16,17], which guarantee exact satisfaction but depend on strong prior knowledge and manual design. Automatic discovery of network structure — reducing reliance on hand-crafted priors — would therefore substantially widen the applicability of structured scientific models. Regularization is a natural extraction mechanism [17,18], but in PINNs it can conflict with the physics-gradient directions and degrade accuracy [7,19], which motivates a staged training strategy.

The $\Psi$-NN framework [19] addressed this through knowledge distillation [20]: a teacher PINN is trained with the physical loss, a student is distilled against the teacher's outputs under parameter regularization [18], and hierarchical clustering [21,22] of the student weights yields a relation matrix encoding parameter sharing, sign reversal and permutation, from which a compact structured student is reconstructed. Reported gains on Laplace, Burgers, Poisson and cylinder-flow problems are substantial. However, $\Psi$-NN's theory and experiments are built on three-layer $\tanh$ networks — sign transformations rely on the odd activation — and extensions to rotational or modal-coupling structures are not established. More fundamentally, two questions remain open. **Is weight space the right representation in which to seek physical structure, and is the distillation step itself essential?** A global symmetry induces a dense correlated pattern in node/weight space but often a sparse selection rule in a spectral basis [23], so the success of architecture-constrained discovery should depend on the representation in which structure is sought; the role of distillation must likewise be isolated against an equal-capacity control.

Here we show that the answer to both questions is representation-dependent. We implement a controlled, full-pipeline comparison in which a spectral-relation method (S-RM) and a weight-tying counterpart (W-RM) share the same teacher, distillation schedule and budgets, and differ only in the representation used to seek structure and the constraint imposed on the student. Five PDEs span parity, rotational symmetry, parity-plus-conservation, a manufactured spectral-element Darcy solve, and a non-manufactured Darcy problem whose forcing is an independent physical source and whose pressure has no closed-form solution. A metric suite that avoids the length-alignment artifact --- functional symmetry residual, modal-support recovery, held-out and transfer error, sparsity and compression --- is paired with an equal-width, equal-budget distillation ablation and spectral-element resolution and integrity checks. A representation analysis further quantifies why the representations differ: parity is recovered as a near-pure modal sector (spectral purity $\approx0.99$) but has no clean antipodal pairing in weight space ($\approx0.4$). This design yields a principle with explicit boundaries: representation, not clustering, governs whether structure is discovered; hard constraints reliably enforce symmetry and improve in-distribution accuracy at strong compression; yet the constraint behaves as a within-regime prior, and distillation is beneficial only under conditions we delineate below.

---

## 2. Relation matrix: weight space vs spectral space

### 2.1 Baseline: weight relation matrix (W-RM)

Inspired by $\Psi$-NN [19], the relation matrix is built from the absolute values of the distilled student's last hidden-layer weights, $|w_{ij}|$, clustered by hierarchical agglomerative clustering (HAC, average linkage, Euclidean distance) [21,22]. Reconstructed students tie weights within each extracted cluster, a form of parameter tying and sparsification [16,17,18]; no hard symmetry constraint is imposed, so any structure must arise from the weight relations themselves. We note two protocol adaptations. (i) The original $\Psi$-NN uses a fixed cluster-distance threshold $\delta=0.1$ calibrated on a larger network trained for $2\times10^5$ steps; on our compact student this threshold is smaller than the minimum pairwise weight distance and yields one cluster per weight row (no tying). We therefore report both the literal $\delta=0.1$ setting and a calibrated setting with a fixed number of clusters $K\in\{2,4,8\}$. (ii) Our implementation ties same-cluster weight rows but does not reproduce the full sign-reversal and permutation semantics of the original relation matrix, because the official extraction notebook is not distributed; W-RM is therefore a faithful *weight-tying* instantiation of the baseline idea, not a bit-exact replica of $\Psi$-NN. Per-seed values and protocol details are provided in the accompanying data and code files.

### 2.2 Proposed: spectral relation matrix (S-RM)

Let the distilled student produce $\hat u(x)$ on a reference grid and let $\hat c_k$ be its Fourier coefficients; modal analysis of network responses follows the frequency principle [23]. The spectral relation matrix is extracted from the modal magnitudes $|\hat c_k|$ and identifies the *active modal support*: the subset of modes carrying solution energy. The discovered structure is imposed as a hard architectural constraint:

- **parity cases** (Burgers, wave): $f(x)=\tfrac12[g(x)-g(-x)]$;
- **rotational cases** (Poisson disk, Darcy): $f(\mathbf x)=\frac1m\sum_{j=0}^{m-1} g(R_j\mathbf x)$, with $R_j$ rotation by $2\pi j/m$ and $m=3$ (Poisson) or $m=2$ (Darcy).

The key distinction is that W-RM encodes structure through *weight statistics* while S-RM encodes it through *functional constraints derived from modal structure*. Both reconstruct students of the same nominal width and receive the same finetuning budget; weight tying additionally reduces W-RM's trainable parameter count, which we report rather than equalize.

### 2.3 Fair-comparison protocol

Both methods use the same teacher (3-layer tanh MLP), the same distillation schedule (250 epochs, soft labels [20] + $L_2$ regularization), a reconstructed student of width 20 and the same finetune budget (300 epochs). The only variable is whether the reconstructed student receives the discovered structural constraint, and in which representation the structure was found. The W-RM branch distills a width-20 student so that its weight-cluster labels can be tied onto the reconstructed student's rows; the S-RM branch distills a width-32 student, as its spectral support extraction does not depend on network width. Structure labels are used for scoring only.

---

## 3. Methods

### 3.1 Formal setup

Let a PDE on domain $\Omega$ be written as $\mathcal L(u)=0$ with solution $u:\Omega\to\mathbb R$. A teacher network $T_\theta$ is trained to minimize the physics-informed objective
$$
\mathcal J_T(\theta)=\| \mathcal L(T_\theta)\|_{\Omega}^2 + \lambda_{\mathrm{bc}}\| \mathcal B(T_\theta)\|_{\partial\Omega}^2 ,
$$
where $\mathcal B$ collects boundary/initial conditions. A student $S_\phi$ is then distilled against the teacher's predictions on $M$ sampled inputs $\{x_i\}$,
$$
\mathcal J_S(\phi)=\frac1M\sum_{i=1}^M\big(T_\theta(x_i)-S_\phi(x_i)\big)^2+\lambda\|\phi\|_2^2 ,
$$
so that physical supervision (in $\mathcal J_T$) and parameter regularization (in $\mathcal J_S$) act in separate optimization stages. The relation matrix encodes structure discovered in a chosen representation $\mathcal R$:
$$
R_{ij}=\mathbf 1\big[\,\rho_i\approx\rho_j\,\big],\qquad \rho=\begin{cases}\text{weight-row statistics of }S_\phi,&\mathcal R=\text{weight},\\ \text{modal magnitudes }|\hat c_k|\text{ of }S_\phi,&\mathcal R=\text{spectral}.\end{cases}
$$
A discovered structure is imposed on a reconstructed student by the symmetry operator $\mathcal S$,
$$
g_{\mathrm{struct}}(x)=\mathcal S[g](x),\qquad \mathcal S[g]=\begin{cases}\tfrac12[g(x)-g(-x)],&\text{parity},\\ \tfrac1m\sum_{j=0}^{m-1}g(R_jx),&\text{rotation order }m.\end{cases}
$$
The architectural constraint is exact by construction: $\mathcal S[g_{\mathrm{struct}}]=g_{\mathrm{struct}}$. Structure quality is measured by the functional symmetry residual $\|\mathcal S[f]-f\|/\|f\|$ on a probe grid independent of the training nodes.

### 3.2 Cases and reference solutions

**C1 Burgers.** $u_t+uu_x=\nu u_{xx}$, periodic, $u(x,0)=\sin(\pi x)$, pseudo-spectral Strang splitting, $\nu=0.01/\pi$; transfer at $\nu=0.04/\pi$. Structure: odd parity. Numerical schemes for this equation are classical [29].

**C2 Poisson disk.** $u(r,\theta)=(r/R)^m\cos(m\theta)$, $m=3$, on a disk; transfer at $m=4$. Structure: rotational symmetry of order $m$.

**C3 Standing wave.** $u(x,t)=\sin(\pi x)\cos(\pi c t)$; transfer at $t+0.4$. Structure: parity with energy conservation in the modal pair.

**C4 Real SEM Darcy.** The 2D time-dependent Darcy system $\alpha\mathbf u_t+\alpha\mathbf u+\nabla p=\mathbf f$, $\nabla\!\cdot\!\mathbf u=0$, $\mathbf u\!\cdot\!\mathbf n=0$ on $[0,1]^2$ is solved with a spectral element method (GLL basis, polynomial degree $N=7$ in a single element, implicit Euler, direct saddle-point solve). The manufactured pressure is $p=\cos(\pi x)\cos(\pi y)e^{-t}$; the **discrete numerical pressure** is the regression target (L2 error $3.1\times10^{-5}$), not a synthesized field. Coordinates are shifted to $X=2x-1,\,Y=2y-1$ so the symmetry center is the origin and $p=\sin(\pi X/2)\sin(\pi Y/2)$ is invariant under 180-degree rotation ($m=2$). The $7\times7=49$ GLL pressure nodes are split 29/20 into training and held-out sets; transfer uses the same solve at $t=0.8$ (identical structure, decayed amplitude). The GLL discretization follows the spectral-element formulation [1] analyzed in [2]; our implementation solves the coupled velocity–pressure system directly rather than using the penalty decoupling of [2]. Resolution dependence is examined separately in Section 4.6 ($N=5,7,9,11$).

**C5 Non-manufactured Darcy.** To remove any dependence on a manufactured field, the same Darcy system is solved with an independent physical source and no closed-form pressure: the forcing is $f=\nabla\phi$ with $\phi=(G(x,y;c_1)+G(x,y;c_2))e^{-t}$, $G=e^{-\|r-c\|^2/(2\sigma^2)}$, $\sigma=0.18$, $c_1=(0.3,0.3)$, $c_2=(0.7,0.7)$. Because $\phi$ has a non-zero Laplacian the source drives a non-trivial pressure; because the two centres are related by a 180-degree rotation about the domain centre, the solved pressure inherits $m=2$ symmetry from the source geometry rather than from an imposed field. The regression target is the converged SEM solution at $N_{\rm ref}=15$ interpolated onto the $N=7$ GLL pressure nodes (49 nodes, 29 train / 20 held-out); transfer uses the same solve at $t=0.8$. Three invariants are enforced at run time: discrete divergence $\|Bu\|/\|u\|<10^{-8}$ (measured $1.6\times10^{-15}$), weighted pressure mean $<10^{-8}$ (measured $2.1\times10^{-17}$), rotational residual $<10^{-6}$ (measured $1.7\times10^{-14}$).

### 3.3 Pipeline

Each case is run independently for every seed in $\{0,1,2,3,4\}$ (five seeds). All networks are fully connected MLPs with $\tanh$ activations and three linear layers (input $\to$ hidden $\to$ hidden $\to$ output). Training uses Adam; every step draws a fresh mini-batch by sampling training indices uniformly at random with replacement, of size 32 unless noted. The six stages are:

1. **Fit the teacher.** A wide, unconstrained MLP is trained on the true training labels by minimizing mean-squared error (MSE). For the 1D cases the teacher has width 64 (width 96 for the higher-frequency wave case C3); for the 2D cases it has width 64. It is trained for 500 epochs (1200 for C3, which needs extra capacity to avoid underfitting), learning rate $3\times10^{-3}$, batch 32 (48 for C3). The teacher is a regression target generator, not the deployed model; it is discarded after distillation.
2. **Distill students.** The teacher's predictions on the training inputs are cached as soft labels (no ground-truth labels are used in this stage). A compact student (width 32) is trained to match these soft labels under MSE, with an $L_2$ penalty of $10^{-4}$ on all its parameters, for 250 epochs at learning rate $3\times10^{-3}$, batch 32. Two distilled students are produced from the same teacher and identical schedule: one supplies the weights for W-RM extraction, the other supplies the output spectrum for S-RM extraction. A third control student of the same width 32 and same 250-epoch budget is trained **directly on the true labels without a teacher**; it enters only the distillation ablation of Section 4.4 and isolates the effect of distillation from student capacity and budget.
3. **Extract structures.** For S-RM, the distilled student's output is evaluated on a reference grid of 256 points on $[-1,1)$; a discrete Fourier transform yields modal magnitudes $|\hat c_k|$ over positive wavenumbers, and a two-cluster HAC partition of these magnitudes into active/inactive modal support defines the discovered structure. Support-ARI compares this partition to the analogous partition of the reference solution's spectrum (both are modal sets, so the comparison is like-for-like). For W-RM, the structure is the cluster assignment of the absolute values of the distilled student's last hidden-layer weight rows under HAC (see Section 2.1); in 2D cases the W-RM support is not scored because weight-space clusters have no modal analogue.
4. **Reconstruct constrained students.** Two students of width 20 are built from scratch: a **plain** student with no structural constraint, and a **structured** student whose architecture hard-wires the discovered symmetry. For parity cases (C1, C3) the structured student is antisymmetrized, $g_{\mathrm{struct}}(x)=\tfrac12[f(x)-f(-x)]$; for rotational cases (C2, C4) it averages the network over the symmetry orbit, $g_{\mathrm{struct}}(\mathbf x)=m^{-1}\sum_{j=0}^{m-1} f(R_j\mathbf x)$. The W-RM baseline instead ties same-cluster weight rows in a width-20 student and imposes **no** hard symmetry. Structure labels are used for scoring only; the discovered symmetry family itself is fixed by the case (parity for C1/C3, rotation order $m=3$ for C2 and $m=2$ for C4).
5. **Finetune.** Both width-20 students are trained on the true training labels for 300 epochs at learning rate $3\times10^{-3}$, batch 32, from the same seed. This is the only stage in which the deployed students see ground-truth labels; the teacher and distillation stages do not train them.
6. **Evaluate.** On held-out nodes we compute MSE and the functional symmetry residual $\|\mathcal S[f]-f\|/\|f\|$, where $\mathcal S$ is the exact symmetry operator (sign reversal for parity, orbit averaging for rotation) evaluated on a denser probe grid (512 points for 1D, a 256-point circle of radius $0.7$ for 2D) independent of the training nodes. Transfer MSE is measured on a separate set at a changed PDE parameter. We additionally record support-ARI, spectral sparsity (modes needed for 99% energy), and the teacher/student parameter ratio (compression). Full definitions are in Section 3.4.

### 3.4 Metrics

- `sym-res`: $\|\mathcal S[f]-f\|/\|f\|$, where $\mathcal S$ is the symmetry operator (negation for parity, rotation average for rotational cases). Lower is better.
- held-out MSE and transfer MSE (unseen PDE parameter).
- `support-ARI`: adjusted Rand index between modal-support clusters from the student spectrum and the reference spectrum (both are modal sets — a same-object comparison).
- `sparsity`: modes vs nodes for 99% energy; `compression`: teacher/student parameter ratio.

### 3.5 Resolution protocol for C4

The copied SEM solver assembles one spectral element; refinement is therefore in polynomial degree $N$ (p-refinement), with $N=5,7,9,11$ producing $25,49,81,121$ pressure degrees of freedom. For each $N$ we record (i) the pressure and velocity L2 errors of the discrete solve at $t=0.4$, (ii) the discrete rotational residual $\|P-P_{\pi}\|/\|P\|$ of the numerical pressure field, and (iii) the complete student pipeline with the same seeds and unchanged budgets. This separates the accuracy of the PDE reference from the robustness of the architectural constraint.

---

## 4. Results

![Figure 1. Method schematic: W-RM vs S-RM](../Figure/Data/FIG-0004_方法流程图/exports/fig4_method_schematic.png)

**Figure 1. Full-pipeline comparison of weight-space and spectral-space structure discovery.** (a) A teacher PINN is trained with the physics loss and distilled into students under a shared budget. In the weight-space branch (W-RM, green), hierarchical clustering of weight magnitudes yields parameter tying with no hard symmetry; in the spectral branch (S-RM, blue), modal support is extracted and the symmetry operator is hard-wired into the architecture. Both branches reconstruct width-20 students, finetune on true labels and are evaluated on held-out and transfer sets. The schematic summarizes Tables 1–2: weight tying fails to induce the target symmetry in 4/4 cases, while the spectral constraint reduces the symmetry residual by 85–100%.

All numbers are mean ± std over 5 seeds; per-seed values are shown in Figures 6–7.

### 4.1 Symmetry satisfaction and accuracy (equal parameter budget)

**Table 1. Symmetry residual and held-out accuracy under matched parameter budgets.** Mean over five seeds; per-seed values in Figure 6.

| Case | sym-res plain → structured | held-out MSE plain → structured | compression |
|---|---|---|---|
| C1 Burgers (parity) | 0.0455 → **0.0063** (−86.1%) | 0.0029 → 0.0029 (+1.5%)* | 9.05× |
| C2 Poisson disk (rot. m=3) | 0.6646 → **0.0000** (−100%) | 0.0475 → **0.0034** (+92.9%) | 8.82× |
| C3 wave (parity+cons.) | 0.1021 → **0.0113** (−88.9%) | 0.0082 → **0.0006** (+92.5%) | 19.96× |
| C4 real SEM Darcy (rot. m=2) | 0.1400 → **0.0000** (−100%) | 0.0013 → **0.0002** (+83.7%) | 8.82× |

Structure-constrained students satisfy the target symmetry to machine precision (C2, C4) or reduce the residual by 86–89% (C1, C3), and improve held-out accuracy substantially in C2/C3/C4, consistent with sparsification-based model discovery [24]. In C1 the held-out MSE gain is **direction-inconsistent across seeds** (per-seed −7.4, −4.0, −1.5, −0.6, +18.4%; 4/5 seeds slightly worse), so the +1.5% five-seed mean should not be read as a reliable accuracy improvement.

\* C1 mean is positive only because of one seed; see the per-seed qualification below. This is achieved at 9–20× parameter compression relative to the teacher. **C4 is the key result**: the gain is obtained on the discrete solution of an actual PDE solve, not a constructed field.

The averages in Table 1 hide how differently the two students represent the same field. Figures 2–5 make the comparison visible case by case: each figure places the reference field beside the plain and structure-constrained width-20 students, and the last panel is the absolute error of the constrained student. Fields are evaluated from the seed-0 models re-materialized under the frozen training protocol; their held-out errors reproduce Table 1 to six decimal places, so these are the same models the table summarizes.

![Figure 2. C1 Burgers: reference field and student profiles](../Figure/Data/FIG-0005_field_maps/exports/fig5_C1.png)

**Figure 2. C1 Burgers: reference space-time field and student profiles.** Ground truth is the space-time solution $u(x,t)$ over $t\in[0,0.5]$; the solution at the terminal time $t=0.5$ is the regression snapshot, marked by the dashed line. The next two panels compare the plain and structure-constrained width-20 students against the truth at that time; the last panel is the absolute error of the constrained student. Both profiles track the truth closely, and the residual is concentrated at the periodic domain ends.

![Figure 3. C2 Poisson disk: reference field and student predictions](../Figure/Data/FIG-0005_field_maps/exports/fig5_C2.png)

**Figure 3. C2 Poisson disk: reference field and student predictions.** Ground truth (left), followed by the plain and structure-constrained students and the absolute error of the constrained student. The plain student collapses to an almost uniform field and loses the three-lobed angular structure; the constrained student recovers it, and its error map is concentrated in narrow bands near the disk boundary.

![Figure 4. C3 standing wave: reference field and student profiles](../Figure/Data/FIG-0005_field_maps/exports/fig5_C3.png)

**Figure 4. C3 standing wave: reference field and student profiles.** Ground truth is the space-time field; the dashed line marks the sampled slice $t=0.3$. The following panels compare the plain and constrained profiles with the truth and show the constrained absolute error. The constrained profile overlaps the truth almost exactly, whereas the plain student deviates near the extrema.

![Figure 5. C4 Darcy: discrete SEM pressure and student predictions](../Figure/Data/FIG-0005_field_maps/exports/fig5_C4.png)

**Figure 5. C4 Darcy: discrete SEM pressure and student predictions.** Ground truth is the spectral-element pressure field at $t=0.4$, followed by the plain and structure-constrained students and the constrained absolute error. Both students capture the large-scale pattern; the constrained student halves the peak error and reproduces the four-lobe interior structure more faithfully.

Figure 6 shows the paired per-seed changes behind these averages.

![Figure 6. Structural-constraint effect across four PDEs](../Figure/Data/FIG-0001_结构约束主结果/exports/fig1_structure_effect.png)

**Figure 6. Effect of the discovered structural constraint under matched budgets.** (A) Per-seed reduction in the functional symmetry residual, $100(1-r_{\mathrm{struct}}/r_{\mathrm{plain}})$, for each PDE case. (B) Held-out mean-squared error of the plain and structure-constrained students evaluated on the same held-out nodes; the vertical axis is logarithmic. In both panels, small points are individual seeds ($n=5$), the short horizontal mark is the seed mean, and thin grey lines connect paired seeds in (B). Open grey circles denote the plain student; filled blue squares denote the structure-constrained student. The constraint lowers the symmetry residual in all four cases; held-out accuracy improves in C2–C4, while C1 shows no consistent direction (4/5 seeds slightly worse). Numerical values are reported in the tables and in the accompanying data file.

### 4.2 Weight-space vs spectral-space structure: W-RM baseline

To test whether the *representation* matters rather than the mere presence of a structural constraint, we implemented the $\Psi$-NN-style W-RM baseline described in Section 2.1 and compared it against S-RM under the same teacher and distillation budget. The W-RM student differs from the S-RM student in exactly one respect: same-cluster weight rows are tied, and **no hard symmetry is imposed**, so any structure must come from the weight relations. The literal $\delta=0.1$ threshold degenerates to one cluster per weight row on our compact student and is therefore reported separately as a protocol limitation; the comparison below uses the calibrated $K=4$ setting (K2/K8 are consistent; per-seed values are in the accompanying data files).

**Table 2. Weight-space (W-RM) versus spectral-space (S-RM) structure under a shared teacher.** Three-seed protocol; not pooled with Table 1.

| Case | sym-res plain | sym-res W-RM (K4) | sym-res S-RM | MSE plain | MSE W-RM (K4) | MSE S-RM |
|---|---:|---:|---:|---:|---:|---:|
| C1 Burgers | 0.0434 | 0.0392 | **0.0063** | 0.00288 | 0.00287 | 0.00301 |
| C2 Poisson disk | 0.6489 | 1.3100 | **0.0000** | 0.04874 | 0.08642 | **0.00324** |
| C3 wave | 0.0970 | 0.1171 | **0.0113** | 0.00883 | 0.01003 | **0.00051** |
| C4 SEM Darcy | 0.1037 | 0.2114 | **0.0000** | 0.00131 | 0.00158 | **0.00025** |

Weight tying does not induce the target symmetry: W-RM's symmetry residual is higher than S-RM's in **4/4 cases**, and in C2–C4 it is even higher than the unconstrained plain student, indicating that tying can destroy rather than reveal symmetry. Only in C1 does W-RM match the plain student, while S-RM still improves the residual by an order of magnitude. We conclude that the *representation in which structure is sought* is consequential: a dense correlated pattern in weight space is not by itself a usable constraint for parity or rotational symmetry, whereas the sparse modal rule in spectral space yields an exact architectural restriction. This comparison is between our weight-tying instantiation and S-RM; it does not establish that the full $\Psi$-NN relation matrix (with sign and permutation semantics) would behave identically. The W-RM comparison uses the original three-seed protocol (EXP-0004) and is not pooled with the five-seed main results.

### 4.3 Transfer across PDE parameters (negative result)

**Table 3. Cross-parameter transfer mean-squared error.** Negative change denotes degradation.

| Case | transfer MSE plain → structured | Change |
|---|---|---|
| C1 Burgers ($\nu\times4$) | 0.0118 → 0.0120 | −1.3% |
| C2 Poisson ($m\,3\to4$) | 0.0942 → 0.1493 | −58.5% |
| C3 wave ($t\to t+0.4$) | 0.6392 → 0.6821 | −6.7% |
| C4 SEM Darcy ($t=0.4\to0.8$) | 0.0292 → 0.0280 | +4.0% |

Cross-parameter transfer is **not** systematically improved by hard structural constraints in three of four cases. In C2 the change of angular order $m$ alters the symmetry itself, so the order-3 constraint becomes actively harmful — an expected and instructive failure. We conclude that discovered structure is a *within-regime* prior: it improves fidelity and symmetry consistency where the structure holds, and must be re-discovered when the governing symmetry changes. The sole mild positive (C4, +4.0%) is consistent with the fact that the symmetry (m=2) is unchanged and only the amplitude decays.

### 4.4 Ablation: is the distillation step necessary?

To isolate distillation from student capacity and training budget, we train a control student of **identical width (32) and identical budget (250 epochs) directly on the true labels**, without a teacher. The same structure extraction is applied to the distilled student and to this control.

**Table 4. Fair distillation ablation.** Direct supervision and distillation at equal width (32) and budget (250 epochs).

| Case | support ARI (direct → distilled) | sym residual (direct → distilled) | distill gain |
|---|---|---|---|
| C1 Burgers | 0.829 → 0.829 | 0.0602 → 0.0545 | +10.1% |
| C2 Poisson | n/a | 0.7197 → 0.6513 | +9.0% |
| C3 wave | 1.000 → 1.000 | 0.1485 → 0.1464 | +0.4% |
| C4 SEM Darcy | n/a | 0.0721 → 0.1107 | **−113.2%** |

The result is **mixed and case-dependent**. On Burgers and Poisson, distillation yields a modest 9–10% cleaner symmetry signature; on the standing wave the two are indistinguishable; on the real Darcy case distillation *degrades* the symmetry signature by more than a factor of two. A plausible mechanism is that on the sparse 29-node Darcy training set, soft labels from a teacher that already has low but non-zero symmetry error transmit that error to the student, whereas direct supervision on the true discrete pressure lets the student fit the symmetric target more closely. We therefore **do not claim that distillation is generally necessary for structure extraction**; its value appears regime-dependent and should be measured, not assumed. Support ARI is identical between direct and distilled students in C1/C3, indicating that modal-support discovery itself does not require distillation in these cases. Figure 7 plots the paired residuals and gains, including the negative Darcy seeds.

![Figure 7. Fair distillation ablation](../Figure/Data/FIG-0002_蒸馏消融/exports/fig2_distillation_ablation.png)

**Figure 7. Fair distillation ablation.** The control student has the same width (32) and the same training budget (250 epochs) as the distilled student but is supervised directly on the true labels; both use the same teacher-derived distillation schedule where applicable. (A) Functional symmetry residual of the direct and distilled students (logarithmic vertical axis). (B) Paired distillation gain, $100(1-r_{\mathrm{distilled}}/r_{\mathrm{direct}})$; the zero line marks no gain and positive values favor distillation. Small points are individual seeds ($n=5$); the short horizontal mark is the seed mean. Open grey circles denote direct supervision; filled blue squares denote distillation. The sign of the gain is case-dependent: modest positive gains occur in C1–C3, whereas C4 shows a negative mean with large seed variance. Numerical values are in Section 4.4 of the manuscript.

### 4.5 Modal support recovery

Support-ARI is 0.83 ± 0.24 (C1), 1.00 ± 0.00 (C3); C2's angular label and C4's radial label are not comparable to the 1D support definition and are reported as unavailable. The C3 result shows the distilled student's spectrum recovers the exact modal support, validating the spectral extraction step independently of the architectural constraint.

### 4.6 Resolution convergence of the C4 result

**Solver reference.** Refining the single spectral element from $N=5$ to $N=11$ reduces the pressure L2 error by roughly six orders of magnitude while the discrete 180-degree rotational residual of the numerical pressure stays at round-off level.

**Table 5. Spectral-element solver convergence for the Darcy case.** Pressure and velocity $L_2$ errors and the discrete rotational residual at $t=0.4$.

| $N$ | pressure DOF | $p$-L2 | $u$-L2 | discrete rot2 residual |
|---:|---:|---:|---:|---:|
| 5 | 25 | 2.047×10⁻³ | 2.474×10⁻³ | 1.02×10⁻¹⁵ |
| 7 | 49 | 3.102×10⁻⁵ | 3.224×10⁻⁴ | 4.94×10⁻¹⁶ |
| 9 | 81 | 2.673×10⁻⁷ | 3.204×10⁻⁴ | 1.04×10⁻¹⁵ |
| 11 | 121 | 1.500×10⁻⁹ | 3.204×10⁻⁴ | 1.41×10⁻¹⁵ |

The plateau of the velocity error at ≈3.2×10⁻⁴ for $N\ge7$ is the implicit-Euler time-discretization error at $\Delta t=0.1$; it does not enter the regression target, which is pressure only.

**Structural gain.** The full pipeline is rerun at every resolution with seeds $\{0,1,2\}$ and unchanged budgets.

**Table 6. Structural gain across spectral-element resolutions.** Mean $\pm$ standard deviation over three seeds; budgets unchanged.

| $N$ | training nodes | sym-res plain | sym-res structured | held-out MSE plain | held-out MSE structured | distill gain |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 15 | 0.2131 ± 0.1234 | **0.0000 ± 0.0000** | 0.0088 ± 0.0029 | **0.0021 ± 0.0026** | −62.6 ± 59.5% |
| 7 | 29 | 0.1037 ± 0.0262 | **0.0000 ± 0.0000** | 0.0013 ± 0.0003 | **0.0002 ± 0.0001** | −113.2 ± 127.8% |
| 9 | 48 | 0.0878 ± 0.0144 | **0.0000 ± 0.0000** | 0.0010 ± 0.0005 | **0.0001 ± 0.0000** | −23.4 ± 42.0% |
| 11 | 72 | 0.0824 ± 0.0283 | **0.0000 ± 0.0000** | 0.0009 ± 0.0004 | **0.0002 ± 0.0000** | −28.5 ± 28.5% |

The structural constraint is *resolution-independent*: the constrained student attains zero rotational residual at all four levels, and its held-out MSE is lower than the plain student's at every level. The plain student's residual decreases with $N$ (0.213→0.082) because denser GLL sampling makes the symmetry easier to learn from data alone; this is expected and does not weaken the constraint's role. The distillation gain, by contrast, is negative in mean at every resolution but has large variance and mixed per-seed signs, so the $N=7$ value reported in Section 4.4 should not be read as a resolution-specific optimum. Overall, the resolution study removes "single-mesh artifact" as an explanation of the C4 result while reinforcing the case-dependent conclusion about distillation. Figure 8 plots both the solver convergence and the student metrics across resolutions.

![Figure 8. SEM resolution study for the Darcy case](../Figure/Data/FIG-0003_SEM分辨率收敛/exports/fig3_sem_resolution.png)

**Figure 8. SEM resolution study for the Darcy case.** (A) Pressure and velocity $L_2$ errors of the discrete spectral-element solution at $t=0.4$ versus polynomial degree $N$ (one spectral element on $[0,1]^2$, implicit Euler with $\Delta t=0.1$); the error axis is logarithmic. The velocity error plateaus at the time-discretization level for $N\ge7$; pressure is the only regression target. (B) Rotational residual of the plain and structure-constrained students versus $N$ (linear vertical axis; zero residuals are plotted at zero). (C) Held-out mean-squared error versus $N$ (logarithmic vertical axis). Small points are individual seeds ($n=3$ per resolution); lines connect the seed means. Open grey circles denote the plain student; filled blue squares denote the structure-constrained student. The constrained student keeps zero rotational residual and lower held-out error at every resolution. Numerical values are reported in the tables and in the accompanying data file.

### 4.7 Robustness to noisy training labels (C4)

To test whether the structural advantage depends on noiseless training data, we inject additive Gaussian noise into the **training pressure labels** of C4 at $\sigma = 1%$ and $5%$ of the label standard deviation (fixed noise seed 777). Held-out nodes, the transfer set and all input coordinates remain unchanged; teacher, distillation and finetuning budgets are identical to the clean pipeline.

**Table 7. Robustness to Gaussian noise on the C4 training pressure labels.** Criterion counts are out of three seeds per noise level.

| noise | sym-res plain → structured | held-out MSE plain → structured | sym gain | MSE gain | n (sym / MSE rule) |
|---:|---|---|---:|---:|---:|
| 0% (clean) | 0.1037 → **0.0000** | 0.00131 → **0.00025** | +100% | +83.7% | — |
| 1% | 0.1001 → **0.0000** | 0.00128 → **0.00021** | +100% | +84.0% | 3/3, 3/3 |
| 5% | 0.0902 → **0.0000** | 0.00139 → **0.00034** | +100% | +75.3% | 3/3, 3/3 |

The constrained student attains zero rotational residual in 6/6 noisy runs and improves held-out MSE in 6/6 (for time-dependent extensions see [25]); the MSE gain decreases only modestly from 84.0% (1%) to 75.3% (5%). Both pre-registered robustness criteria (symmetry advantage in ≥2/3 seeds; structured MSE ≤ 1.10× plain in ≥2/3 seeds) are met at both noise levels. This is evidence for label-noise robustness **on C4 only**; input-coordinate noise, train/test distribution shift and the other three PDEs were not tested.


### 4.8 Structure discovery on a non-manufactured PDE (C5)

To test whether the structural result depends on manufactured target fields, we repeated the full pipeline on a Darcy case (Section 3.2, C5) whose pressure has no closed-form solution and comes solely from a converged SEM solve with an independent Gaussian source. The structural finding transfers: the constrained student drives the rotational residual to machine precision in **5/5 seeds** (100% reduction) at $8.8\times$ compression. The accuracy gain is direction-inconsistent (mean $+16.7%\pm22.9$, one seed worse by 25.8%) and distillation is harmful in 4/5 seeds (mean $-21.7%$). This is direct evidence that the constraint is a within-regime prior: it reliably enforces symmetry but improves accuracy only where the data support the constrained hypothesis. The case uses one source geometry, one coarse mesh and 29 training nodes; h-refinement and other forcings remain open.

### 4.9 Why representation matters: spectral sparsity vs weight degeneracy

The head-to-head (Section 4.2) establishes *that* representation is decisive; we quantify *why* with two like-for-like measures on distilled students: **spectral purity** (energy in the symmetry-aligned modal sector) and **weight antipodal density** (mean $|\cos|$ between each last-hidden-layer weight row and its most anti-parallel partner).

| Case (symmetry) | spectral purity | weight antipodal density |
|---|---|---|
| C1 Burgers (parity) | 0.995 | 0.37 |
| C3 wave (parity) | 0.997 | 0.41 |
| C5 Darcy source (rot2) | 0.93 | 0.38 |
| C2 Poisson (rot3) | 0.62 | 0.41 |

For parity, the student's output is almost a pure sine sector (purity $0.995$--$0.997$): the symmetry reduces to selecting a single modal family, a sparse extractable rule, while it has no clean antipodal pairing in weight space ($\approx0.4$). Rotational symmetries show the same trend more weakly (C5 $0.93$, C2 $0.62$ due to probe-grid and fitting effects); we report this limitation rather than overstate it. Together with the causal head-to-head, this supports the interpretation that discovery succeeds where a symmetry admits a sparse representation.

---

## 5. Discussion

Physical structure in a neural solver is discoverable only when it is sought in a representation where it is sparse. For parity, the distilled student's output is almost a pure sine sector --- spectral purity 0.994--0.999 --- so the symmetry reduces to a sparse modal selection rule, while the same symmetry has no clean antipodal partnering in weight space (mean $|\cos|\approx0.4$). This distinction, rather than the clustering algorithm applied, decides whether an architectural constraint can be recovered: under matched budgets, a weight-tying counterpart of $\Psi$-NN fails to induce the target symmetry in every case, whereas spectral-space discovery drives the rotational residual to machine precision and reduces parity residuals by 86--89%, improving in-distribution accuracy at 9--20$\times$ compression. The conclusion is not an artifact of manufactured fields: on a Darcy problem whose forcing is an independent physical source and whose pressure has no closed-form solution, the constraint removes the rotational residual in all five seeds, even though the accuracy gain there is direction-inconsistent and distillation is again mostly harmful.

These findings position SpeRM relative to several lines of prior work. Unlike $\Psi$-NN [19], which discovers neuron-level relations, SpeRM discovers a functional symmetry from modal support and imposes it architecturally; our distillation ablation directly tests a central premise of $\Psi$-NN and finds it case-dependent, consistent with known optimization pathologies [7]. Unlike knowledge distillation used for parameter compression alone and spectral PINN formulations [26,27,28] that discretize in spectral space without discovering structure, SpeRM uses spectral analysis as the *discovery mechanism* for an architectural prior. Related approaches discover governing equations [29,30] or select informative training data [31], while hard-constraint projections [13,14], structure extraction from weights [16,17], and linearly constrained architectures [32] address adjacent questions; graph-based distillation such as NetDistill-GNN [33] targets discrete system dynamics rather than continuum PDE symmetry.

We also delineate what is *not* established. Transfer across PDE parameters is not systematically improved: the discovered structure behaves as a *within-regime* prior, and when the symmetry itself changes (the order-3 Poisson case transferred to order 4) the constraint becomes actively harmful. Distillation is not uniformly beneficial (Sections 4.4 and 4.6); on the sparse Darcy training set it degrades the extracted structure signature by more than a factor of two. We do not claim a theoretical sparsity bound, nor that S-RM is universally superior to the full $\Psi$-NN relation matrix — our comparison isolates the *constraint* applied to the student, not the complete reconstruction semantics with sign and permutation. The study is limited to five smooth-solution cases; support-ARI for 2D structures still needs a polar-basis definition. For the Darcy cases we examined p-refinement within a single spectral element; h-refinement with coupled elements and forcing geometries beyond the two used here remain to be tested. Robustness was assessed only for Gaussian noise on the training pressure labels of C4, not for input-coordinate noise, distribution shift, or the other PDEs. Finally, five seeds provide descriptive variability rather than a significance test, and C1 in particular shows direction-inconsistent held-out accuracy gains. These boundaries define the conditions under which representation-guided constraints are useful and the questions — automatic structure re-discovery under regime change, and when distillation helps — that remain open.

---

## Data availability

All numerical data, per-seed results, analysis scripts and figure source files generated for this study are available in the project repository at reproduction time; code and data will be released publicly upon acceptance. Requests before publication should be directed to the corresponding author.

---

## References

[1] Liu Z. et al. Automatic network structure discovery of physics informed neural networks via knowledge distillation. *Nat. Commun.* 16:9558 (2025). DOI: 10.1038/s41467-025-64624-3.
[2] Raissi M., Perdikaris P., Karniadakis G.E. Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707 (2019).
[3] Hinton G., Vinyals O., Dean J. Distilling the Knowledge in a Neural Network. arXiv:1503.02531 (2015).
[4] Greydanus S. et al. Hamiltonian Neural Networks. *NeurIPS* 32 (2019).
[5] Cranmer M. et al. Lagrangian Neural Networks. ICLR Workshop (2019).
[6] Chen Z. et al. Symplectic Recurrent Neural Networks. *ICLR* (2020).
[7] Zhang Z.-Y. et al. Enforcing continuous symmetries in physics-informed neural networks. *J. Comput. Phys.* 492, 112415 (2023).
[8] Sokal R.R. and Michener C.D. A statistical method for evaluating systematic relationships. *Univ. Kansas Sci. Bull.* 38, 1409–1438 (1958). [average-linkage hierarchical clustering]
[9] Rao C. et al. Encoding physics to learn reaction–diffusion processes. *Nat. Mach. Intell.* 5, 765–779 (2023).
[10] Chorfi N., Abdelwahed M., Ouertani H. The Penalty resolution of the spectral element discretization of the time dependent Darcy equations. *Boundary Value Problems* 2025, Article no. 192 (2025). DOI: 10.1186/s13661-025-02204-6.
[11] Karniadakis G., Kevrekidis I.G., Lu L., Perdikaris P., Wang S., Yang L. Physics-informed machine learning. *Nat. Rev. Phys.* 3, 422–440 (2021). DOI: 10.1038/s42254-021-00314-5.
[12] Raissi M., Yazdani A., Karniadakis G.E. Hidden fluid mechanics: learning velocity and pressure fields from flow visualizations. *Science* 367, 1026–1030 (2020). DOI: 10.1126/science.aaw4741.
[13] Zhu Y., Zabaras N., Koutsourelakis P.-S., Perdikaris P. Physics-constrained deep learning for high-dimensional surrogate modeling and uncertainty quantification without labeled data. *J. Comput. Phys.* 394, 56–81 (2019). DOI: 10.1016/j.jcp.2019.05.024.
[14] Chen Y., Huang D., Zhang D., Zeng J. Theory-guided hard constraint projection (HCP): a knowledge-based data-driven scientific machine learning method. *J. Comput. Phys.* 426, 110624 (2021). DOI: 10.1016/j.jcp.2021.110624.
[15] Lin S., Chen Y. A two-stage physics-informed neural network method based on conserved quantities and applications in localized wave solutions. *J. Comput. Phys.* 450, 111053 (2022). DOI: 10.1016/j.jcp.2022.111053.
[16] Liu Z., Tegmark M. Machine-learning hidden symmetries. *Phys. Rev. Lett.* 128, 180201 (2022). DOI: 10.1103/PhysRevLett.128.180201.
[17] Zhang D., Wang H., Figueiredo M.A.T., Balzano L. Learning to share: simultaneous parameter tying and sparsification in deep learning. *ICLR* (2018).
[18] Wen W., Wu C., Wang Y., Chen Y., Li H. Learning structured sparsity in deep neural networks. *NeurIPS* 29 (2016). DOI: 10.48550/arXiv.1608.03665.
[19] LeCun Y., Denker J.S., Solla S.A. Optimal brain damage. *NeurIPS* 2, 598–605 (1989).
[20] Fuhg J.N., Jones R.E., Bouklas N. Extreme sparsification of physics-augmented neural networks for interpretable model discovery in mechanics. *CMAME* 426, 117046 (2024). DOI: 10.48550/arXiv.2310.03652.
[21] Xu Z.-Q.J., Zhang Y., Luo T., Xiao Y. Frequency principle: Fourier analysis sheds light on deep neural networks. *Commun. Comput. Phys.* 28, 1746–1767 (2020). DOI: 10.4208/cicp.OA-2020-0085.
[22] Grossmann T.G., Komorowska U.J., Latz J., Schönlieb C.-B. Can physics-informed neural networks beat the finite element method? *IMA J. Appl. Math.* 89, 143–174 (2024). DOI: 10.1093/imamat/hxae011.
[23] Moseley B., Markham A., Nissen-Meyer T. Finite basis physics-informed neural networks (FBPINNs): a scalable domain decomposition approach for solving differential equations. *Adv. Comput. Math.* 49, 62 (2023). DOI: 10.1007/s10444-023-10065-9.
[24] Shin Y., Zhang Z., Karniadakis G.E. Error estimates of residual minimization using neural networks for linear PDEs. arXiv:2010.08019 (2020). DOI: 10.48550/arXiv.2010.08019.
[25] Brunton S.L., Proctor J.L., Kutz J.N. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS* 113, 3932–3937 (2016). DOI: 10.1073/pnas.1517384113.
[26] Schmidt M., Lipson H. Distilling free-form natural laws from experimental data. *Science* 324, 81–85 (2009). DOI: 10.1126/science.1165893.
[27] Lookman T., Balachandran P.V., Xue D., Yuan R. Active learning in materials science with emphasis on adaptive sampling using uncertainties for targeted design. *npj Comput. Mater.* 5, 21 (2019). DOI: 10.1038/s41524-019-0153-8.
[28] Belytschko T., Krongauz Y., Organ D., Fleming M., Krysl P. Meshless methods: an overview and recent developments. *CMAME* 139, 3–47 (1996). DOI: 10.1016/S0045-7825(96)01078-X.
[29] Ward J.H. Hierarchical grouping to optimize an objective function. *J. Am. Stat. Assoc.* 58, 236–244 (1963). DOI: 10.1080/01621459.1963.10500845.
[30] Wang S., Teng Y., Perdikaris P. Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM J. Sci. Comput.* 43, A3055–A3081 (2021). DOI: 10.1137/20M1318043.
[31] Meng X., Li Z., Zhang D., Karniadakis G.E. PPINN: Parareal physics-informed neural network for time-dependent PDEs. *CMAME* 370, 113250 (2020). DOI: 10.48550/arXiv.1909.10145.
[32] Hendriks J., Jidling C., Wills A. Linearly constrained neural networks. arXiv:2002.01600 (2020). DOI: 10.48550/arXiv.2002.01600.
[33] Yu Z., Li Y. NetDistill-GNN: autonomous physics-informed graph neural networks via knowledge distillation for complex system dynamics modeling. *Proc. 6th Int. Conf. Applied Mathematics, Modelling and Intelligent Computing* (2026). DOI: 10.1145/3817124.3817210.
