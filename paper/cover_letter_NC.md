21 December 2026

Editorial Office  
Nature Communications

Dear Editor,

We submit our manuscript entitled **“Representation, not clustering, governs automatic structure discovery in neural PDE solvers”** for consideration as an Article in *Nature Communications*.

This manuscript is a controlled re-examination, and in our view a necessary correction, of a central premise of the *Nature Communications* $\Psi$-NN framework (Liu et al., *Nat. Commun.* 16:9558, 2025): that automatic structure discovery in neural PDE solvers is driven by weight-space relations extracted after knowledge distillation. Our results show that what determines success is the representation in which structure is sought, and that distillation is neither necessary nor generally beneficial.

The central results are:

1. **A causal head-to-head.** A spectral-relation method (S-RM) and a faithful weight-tying counterpart of $\Psi$-NN share the same physics-informed teacher, distillation schedule and budgets, and differ only in representation. Weight tying fails to induce the target symmetry in all four head-to-head cases, while spectral-space discovery drives rotational residuals to machine precision and reduces parity residuals by 86–89% at 9–20× parameter compression.

2. **A mechanism and positive controls.** For parity, the student response is almost a pure sine sector (spectral purity $\approx0.99$), a sparse selection rule, whereas the same symmetry has no clean antipodal encoding in weight space ($\approx0.4$). New oracle and teacher-free controls show that the S-RM student reaches the hard-constraint upper bound and that direct spectral extraction without a teacher performs comparably. The advantage therefore comes from representation and the architectural constraint, not from distillation.

3. **Statistics and non-manufactured PDE evidence.** The two cases with unstable seed direction (Burgers and the real spectral-element Darcy solve) are extended to ten seeds with percentile bootstrap intervals: C1 symmetry reduction is +87.0% [83.6, 89.7] but held-out MSE is +2.6% [−2.8, 8.6] with only 4/10 seeds positive; C4 gains are +100% [100, 100] in symmetry and +70.0% [54.8, 82.2] in held-out MSE with 10/10 seeds positive. A separate Darcy case driven by an independent physical source, with no closed-form pressure, confirms that the result is not an artifact of manufactured fields or a single mesh.

4. **Honest boundaries.** The discovered constraint behaves as a within-regime prior: it does not improve cross-parameter transfer, and equal-budget distillation under a physics-informed teacher is mostly harmful. These boundaries are part of the contribution, not omitted caveats.

We believe this correction is particularly appropriate for *Nature Communications*: it revisits a premise introduced in a paper published by the journal, supplies a general design principle for scientific machine learning, and specifies when representation-guided structure discovery succeeds. The manuscript is structured with Methods following the Discussion and contains ten display items. All data, code, analysis scripts and figure sources are publicly archived at https://github.com/gengyanhui111-boop/spectral-structure-discovery-for-pinn-via-distillation-and-modal-relation-matrices.

The manuscript is original, has not been published previously and is not under consideration elsewhere. The author has read and approved the final version and declares no competing interests. Submission is single-blind; author name and affiliations are included in the manuscript.

Thank you for considering our submission.

Sincerely,

Yanhui Geng  
Department of Civil Engineering, Hebei University of Water Resources and Electric Engineering, Cangzhou 061001, China  
Hebei Technology Innovation Center of Phase Change Thermal Management of Data Center, Cangzhou 061001, China
