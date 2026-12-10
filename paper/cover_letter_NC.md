[Date]

Editorial Office
Nature Communications

Dear Editor,

We submit our manuscript entitled "Representation, not clustering, governs automatic structure discovery in neural PDE solvers" for consideration in Nature Communications.

This work addresses a question of broad relevance to scientific machine learning: when physical structure is to be discovered automatically from a neural PDE solver, what actually determines success? Through a controlled, full-pipeline comparison we show that the answer is the representation in which structure is sought, not the clustering mechanism applied, and that the distillation step on which prior approaches depend is not essential.

The central results are:

1. **A causal head-to-head.** A spectral-relation method (S-RM) and a faithful weight-tying counterpart of $\Psi$-NN (W-RM) share the same teacher, distillation schedule and budgets, and differ only in representation. Weight tying fails to induce the target symmetry in every case, while spectral-space discovery drives the rotational residual to machine precision and reduces parity residuals by 86--89%, at 9--20$\times$ parameter compression.

2. **A mechanism.** For parity, the distilled student's response is almost a pure sine sector (spectral purity 0.994--0.999), a sparse selection rule, whereas the same symmetry has no clean antipodal encoding in weight space (density $\approx0.4$). This explains why structure is recoverable in one representation and not the other.

3. **A non-manufactured PDE test.** Beyond four benchmark cases, we solve a two-dimensional Darcy problem driven by an independent physical source whose pressure has no closed-form solution. The structural constraint removes the rotational residual in 5/5 seeds, with numerical-integrity checks confirming machine-precision divergence constraints, pressure gauge and symmetry; this rules out manufactured-field and single-mesh explanations.

4. **Honest boundaries.** The discovered constraint behaves as a within-regime prior: it does not improve cross-parameter transfer, and equal-budget distillation is harmful in most cases, especially on sparse data. We frame these not as failures but as the conditions under which automatic structure discovery succeeds.

We believe the finding -- that representation, rather than algorithmic sophistication, governs whether a neural solver can discover and hard-wire physical structure -- will interest readers working on physics-informed learning, model reduction, and scientific machine learning more broadly. All numerical data, per-seed results, analysis scripts and figure sources are archived in a code repository; figures meet the journal's display-item policy, and the manuscript is structured with Methods following Discussion.

The manuscript is original, has not been published previously and is not under consideration elsewhere. All authors have read and approved the final version and declare no competing interests. The manuscript contains no author-identifying information for double-blind review; author names, affiliations and contact details are provided separately in the submission system.

Thank you for considering our submission.

Sincerely,

[Corresponding Author — to be entered in the submission system]
[Affiliation]
[Email]
