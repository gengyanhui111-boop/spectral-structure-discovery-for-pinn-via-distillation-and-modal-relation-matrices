# SpeRM → NC 语言润色样章

**说明**：只给关键段落（题目 / 摘要 / 引言结尾 / Discussion 开头），不代写整篇。每段含 Before → After 与依据。**采用前请逐句核对数字与原始记录一致**。
**NC 硬约束已满足**：标题 ≤15 词、摘要 ≤200 词且无引用。

---

## 1. 题目（Title）

当前 14 词，合规但**描述性**（只说做了什么，没说发现了什么）。NC 标题应有主张。

| | 文本 | 词数 |
|---|---|---|
| Before | Spectral structure discovery for physics-informed neural networks via knowledge distillation and modal relation matrices | 14 |
| **After（推荐）** | **Representation, not clustering, governs automatic structure discovery in neural PDE solvers** | 11 |

**备选**（按主张强度递减）：
- Spectral representation determines the symmetry a physics-informed network can discover（10 词）
- The representation decides what physical structure a neural network learns（10 词）

**依据**：评审关注点"贡献是否清晰"。新标题把中心论断（representation 决定成败）前置，且与 NC 原文题目（描述方法）形成明显区隔。

**副作用**：改标题后 cover letter 首段的 entitled 必须同步（P0-1 见就绪度报告）。

---

## 2. 摘要（Abstract）— 重写

**Before**：286 词、含 `[1]` 引用 → 同时违反 NC 的 200 词上限和"摘要不得含参考文献"两条硬规。

**After（187 词，无引用，可直接替换）**：

> Physics-informed neural networks embed physical laws through loss functions that constrain average residuals but cannot guarantee structural fidelity. Automatically discovering and hard-wiring physical structure would remove this limitation, yet two questions remain unresolved: does the representation in which structure is sought matter more than the clustering mechanism, and is the distillation step on which discovery depends essential? We answer both with a controlled, full-pipeline comparison across four partial differential equations, including a two-dimensional Darcy problem solved by spectral elements. Structure discovered in spectral modal space and imposed as a hard architectural constraint suppresses symmetry residuals by 86–100% and improves held-out accuracy by up to 93% at 9–20× compression. In direct head-to-head tests, a weight-tying counterpart fails to induce the target symmetry in all four cases, identifying representation — not clustering — as the decisive factor. Imposing the constraint does not, however, improve cross-parameter transfer, and an equal-budget ablation shows that distillation can degrade the discovered structure by 113% on the sparse Darcy problem. These results establish representation-guided constraints as a reliable route to compact, symmetry-faithful surrogates within a known regime, and delineate the conditions under which automatic structure discovery succeeds or fails.

**改动要点与依据**：
| 变化 | 依据 |
|---|---|
| 删掉 `[1]`，把 Ψ-NN 并入"two questions"叙述 | NC 摘要禁止引用；同时避免把写作锚定在他人框架上 |
| 中心论断句前置（"identifying representation—not clustering—as the decisive factor"） | NC 摘要须含明确发现，不能只报方法 |
| `85%` → `86%` | 与 Table 1 的 C1 −86.1% 对齐（修 P0-3） |
| 负面结果压缩为一句并接"delineate the conditions" | 把局限转成贡献（叙事主线 3），NC 语境下不再显得"效果有限" |
| 保留全部关键数字（86–100%、93%、9–20×、113%、4/4） | 可溯源，评审要看到具体结果 |

---

## 3. 引言结尾（End of Introduction）

**Before**（当前 §Introduction 末段，第 52 行）：
> Here we address both questions with a controlled full-pipeline study. We implement a complete teacher→distill→extract→reconstruct→finetune pipeline for a Ψ-NN-style weight-tying baseline (W-RM) and the proposed spectral-relation method (S-RM), sharing the same teacher, distillation schedule and budgets, and compare them head to head. Four PDE cases span parity, rotational symmetry, parity-plus-conservation, and a real spectral-element Darcy solve, so the central result rests on the discrete solution of an actual PDE rather than a constructed field. A rigorous metric suite avoids the length-alignment artifact of preliminary reports: functional symmetry residual, held-out and transfer mean-squared error, modal-support recovery, sparsity and compression. A fair distillation ablation isolates distillation against an equal-width, equal-budget directly supervised student, and a spectral-element resolution study separates discretization error of the reference solution from the structural gain of the student. This design lets us state the boundary explicitly rather than conceal it: structural constraints reliably improve symmetry satisfaction and in-distribution accuracy under equal budgets, but do not systematically improve cross-parameter transfer, and distillation is not uniformly beneficial.

**After**：
> Here we show that the answer to both questions is representation-dependent. We implement a controlled, full-pipeline comparison in which a spectral-relation method (S-RM) and a weight-tying counterpart (W-RM) share the same teacher, distillation schedule and budgets, and differ only in the representation used to seek structure and the constraint imposed on the student. Four PDEs span parity, rotational symmetry, parity-plus-conservation, and a spectral-element Darcy solve, so the central claim is tested on the discrete solution of an actual PDE solve rather than a constructed field. A metric suite that avoids the length-alignment artifact of preliminary reports — functional symmetry residual, modal-support recovery, held-out and transfer error, sparsity and compression — is paired with an equal-width, equal-budget distillation ablation and a spectral-element resolution study. This design yields a principle with explicit boundaries: representation, not clustering, governs whether structure is discovered; hard constraints reliably enforce symmetry and improve in-distribution accuracy at strong compression; yet the constraint behaves as a within-regime prior, and distillation is beneficial only under conditions we delineate below.

**依据**：评审关注点"引言是否提出明确命题"。把末句从"我们做了什么设计"升级为"我们得到一条带边界的原理"，与摘要和 Discussion 形成一致的主张链。

---

## 4. Discussion 开头

**Before**（当前 §Discussion 首句，第 348 行）：
> This study asked whether the representation in which structure is sought — rather than the clustering mechanism alone — governs the success of automatic structure discovery in PINNs, and whether the distillation step is indispensable. Under matched budgets, structure discovered in spectral modal space and imposed as a hard architectural constraint yields students that satisfy the target symmetry far more accurately …

**After**：
> Physical structure in a neural solver is discoverable only when it is sought in a representation where it is sparse. Global symmetries manifest as dense correlations in weight space but as sparse selection rules in a modal basis; our head-to-head comparison shows that this distinction, rather than the clustering algorithm applied, decides whether an architectural constraint can be recovered at all. Under matched budgets, spectral-space discovery yields students that satisfy the target symmetry to machine precision or reduce the residual by 86–89%, and improve in-distribution accuracy at 9–20× compression — including on the discrete pressure of a spectral-element Darcy solve, where the result persists across four polynomial refinements and 1%/5% label noise.

**依据**：NC 要求 Discussion "succinct, with a clear take-home"。第一句直接给原理（take-home），不复述研究问题；把 4/4 对照的数理机制（dense vs sparse）作为解释框架，回应"为什么 representation 决定成败"这一机制追问。

**副作用**：这段引入了"dense correlations / sparse selection rules"的机制性断言，须与第 5 节"必须补的证据"中的 representation 定量分析配套——否则评审会追问依据。若暂不补实验，可把首句改为较弱的 "Our results are consistent with structure being discoverable where it admits a sparse representation …"。

---

## 5. 采用清单（逐项确认）

- [ ] 标题替换 + cover letter entitled 同步
- [ ] 摘要替换为 187 词版本，删除 `[1]`，`85%`→`86%`
- [ ] 引言末段替换（主张链）
- [ ] Discussion 首段替换（先决定是否补机制实验）
- [ ] 全文 `\cite{liu2025}` 仍在（不在摘要里即可）
- [ ] md 版同步（摘要、引言、Discussion 三处）
- [ ] 重编译 tex，核 0 overfull / 0 undefined
