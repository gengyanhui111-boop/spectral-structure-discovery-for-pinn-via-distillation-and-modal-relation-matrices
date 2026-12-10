[Date]

Editor-in-Chief
Computer Methods in Applied Mechanics and Engineering

Dear Editor,

We submit our manuscript entitled "Spectral structure discovery for physics-informed neural networks via knowledge distillation and modal relation matrices" for consideration in *Computer Methods in Applied Mechanics and Engineering*.

The work addresses a specific question raised by the $\Psi$-NN framework: when physical structure is discovered automatically from a physics-informed network, does the representation in which structure is sought matter, and is the distillation step that precedes discovery essential? We answer with a controlled, full-pipeline comparison in which a spectral modal-support representation is used to derive a hard architectural constraint, against a weight-relation baseline under identical teacher, distillation and finetuning budgets.

The manuscript makes the following contributions:

1. A complete teacher → distillation → structure extraction → reconstruction → finetuning pipeline applied to four PDEs: Burgers, Poisson on a disk, a standing wave, and a two-dimensional time-dependent Darcy problem solved by a spectral element method with a GLL basis and a direct saddle-point solve.
2. A real PDE reference in the Darcy case: the regression target is the discrete numerical pressure of the spectral-element solve, not a synthesized field. The result is checked at four polynomial degrees (N = 5, 7, 9, 11); the pressure L2 error decreases from 2.0 × 10⁻³ to 1.5 × 10⁻⁹, while the structural result is unchanged. We also report robustness under 1% and 5% Gaussian noise on the training pressure labels.
3. A rigorous, leakage-free metric suite: functional symmetry residual on the same function object, modal-support recovery with a same-object adjusted Rand index, held-out and cross-parameter transfer errors, sparsity and compression ratio.
4. A fair distillation ablation that isolates distillation from student capacity and training budget by using an equal-width, equal-budget directly supervised control student.

Under matched budgets, the structure-constrained students reduce symmetry residuals by 86–100% and improve held-out accuracy by up to 93% at 9–20× parameter compression. We also report the limits plainly: cross-parameter transfer is not systematically improved, and distillation is not uniformly beneficial — it degrades the extracted structure signature in the Darcy case. We believe this combination of a verified numerical reference, a resolution study and honestly reported negative results makes the manuscript suitable for the readership of CMAME, which spans computational mechanics, model reduction and machine-learning methods for PDEs.

This manuscript is original, has not been published previously and is not under consideration elsewhere. All authors have read and approved the final version. The authors declare no competing interests. The manuscript file contains no author-identifying information for double-blind review; author names, affiliations and the corresponding author's contact details are provided separately in the submission system. Data and code are available from the authors upon reasonable request.

Thank you for considering our submission.

Sincerely,

[Corresponding Author — to be entered in the submission system]
[Affiliation]
[Email]
