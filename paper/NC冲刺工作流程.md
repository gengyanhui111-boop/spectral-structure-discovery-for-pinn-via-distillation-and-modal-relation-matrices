# SpeRM → Nature Communications 冲刺工作流程

**日期** 2026-12-10 | **目标** 冲 NC | **模式** 证据线 + 稿件线并行
**原则** 证据线（P0）决定能否投 NC，先行；稿件线（叙事/结构/格式）同步推进；投稿动作由作者本人拍板。
**归档** 所有计算代码与结果提交至 GitHub 私有仓库 `spectral-structure-discovery-for-pinn-via-distillation-and-modal-relation-matrices`。

---

## 0. 现状判断（为什么这么排）

| 项 | 结论 |
|---|---|
| 现有四算例 | C1 Burgers、C3 wave 是解析解；C2 Poisson disk 是解析解；C4 用真 SEM 求解，但 forcing 由制造解 $p=\cos\pi x\cos\pi y e^{-t}$ 反推（`solver.py:exact_solution`+`forcing` 绑定） |
| NC 攻击点 | "全部是构造场——在真实问题上行不行？" + "representation 决定成败只是定性一句话，机制在哪？" |
| 故 P0 两项 | ① 一个非构造真实 PDE/反问题；② representation 决定成败的定量机制 |
| 稿件线 | 叙事重构 + 结构改造 + 格式合规 + 跨文件同步，不依赖 P0 结果，可并行先做 |

---

## 1. 任务总表（状态实时更新）

| # | 阶段 | 任务 | 产出 | 状态 |
|---|---|---|---|---|
| 55-A | 证据线 P0-A | 真实 PDE 案例：移除制造解 forcing，改用独立源项/真实 BC 的 Darcy SEM 求解 | `method/cases.py` 新增 case；结果 JSON | 进行中 |
| 55-B | 证据线 P0-B | representation 定量机制：权重空间相关结构 vs 谱支持稀疏度对照 | `experiment/EXP-0006_representation_mechanism/` | 待开始 |
| 52 | 稿件线 阶段1 | 主张型标题、187 词无引用摘要、引言结尾、Discussion 开头、数字口径 85→86 | `manuscript_v5_nc.tex/.md` | 待开始 |
| 53 | 稿件线 阶段2 | Methods 后置、去 Conclusion、图表合并至 ≤10、章节重排 | `manuscript_v5_nc.tex` | 待开始 |
| 54 | 稿件线 阶段3 | md 同步、NC 版封面信、supplementary 引用处理 | `cover_letter_NC.md` 等 | 待开始 |
| 56 | 校验 | pdflatex 两遍编译、0 overfull/0 undefined、词数、数据一致性 | 编译报告 | 待开始 |
| 57 | 归档 | 代码 + 结果 + NC 稿件提交 GitHub | commit | 待开始 |
| 58 | 决策 | 投 NC 或转投 CMAME | 由作者拍板 | 待开始 |

---

## 2. 证据线：P0 详细设计

### P0-A · 非构造真实 PDE（C5）

**目标**：提供一个真值来自"实际 PDE 数值解、且非制造解"的案例，堵住"构造场"质疑。

**设计**（在现有 SEM 框架上最小改动）：
1. 保留 SEM 求解器与鞍点求解，去掉 `exact_solution/forcing` 绑定。
2. forcing 改为**独立给定的源项**，例如光滑局部源 $f(x,y,t)=A\sin(\pi x)\sin(\pi y)e^{-t}$ 配合无滑移/无流边界，压力场无解析闭式解。
3. 真值 = 细网格 SEM 参考解（$N=15$），粗网格 $N=7$ 作学生回归目标；误差用网格间比较估计，不用制造解。
4. 对称性：源项与域关于中心 180° 旋转对称 ⇒ 压力场具备 $m=2$ 结构，由 PDE + 源对称性保证，非人工构造。
5. 复用现有五阶段 pipeline（teacher→distill→extract→reconstruct→finetune），新增 case 只需在 `CASES` 注册。

**验收**：C5 的 sym-res plain→structured 显著下降、held-out MSE 不劣化；参考解 L2 随 N 收敛。若对称性不成立（源项选择破坏结构），如实报告并调整源项，不改判据。

### P0-B · representation 决定成败的定量机制

**目标**：把"谱空间稀疏、权重空间稠密"从引言一句定性论断，升级为可写入 Results 的定量证据。

**设计**：
1. 对同一对称群，定义并计算两个量：
   - **权重空间相关结构**：蒸馏学生末层权重行之间的相关矩阵，量化对称相关模式的秩/有效自由度（稠密度）。
   - **谱支持稀疏度**：达到 99% 能量所需模态数 / 总模态数（已有 `energy_sparsity`）。
2. 对照：在 4(+1) 算例上计算"结构披露度"——权重聚类标签 vs 谱聚类标签对真实结构标签的 ARI。
3. 预期：谱表示稀疏且 ARI 高；权重表示稠密且 ARI 低。这解释"为什么 representation 决定成败"，直接回应机制追问。

**验收**：给出一张表（每算例：权重有效自由度、谱稀疏度、两种 ARI），写入 Results 新增小节；若结果不支持预期，如实报告并弱化 Discussion 的机制断言（样章已给弱化版措辞）。

---

## 3. 稿件线：阶段1–3 清单

- 阶段1：应用 `NC润色样章.md`（标题 11 词、摘要 187 词无引用、引言结尾主张链、Discussion 首段机制框架）；统一 85%→86%；关键词 7→6。
- 阶段2：章节顺序改 Introduction→Results→Discussion→Methods→声明；去独立 Conclusion；display items 从 15 压到 ≤10；图号全篇 `\ref` 自动引用。
- 阶段3：md 版同步三处；cover letter 改 NC 版（新标题 + 主张型叙事）；处理两处 supplementary 引用（改为指向随稿数据文件，双盲期不指向私有仓库）。

---

## 4. 决策点（需作者拍板，不擅自动作）

| 决策 | 选项 | 建议 |
|---|---|---|
| P0 补完后投哪儿 | NC / CMAME / 转投系列 | 补完两项 P0 再投 NC；否则 CMAME 已就绪 |
| Discussion 机制断言强度 | 强断言 / 弱化措辞 | 取决于 P0-B 是否支持预期 |
| 投稿系统动作 | 作者信息、ORCID、查重、利益冲突、点击提交 | 全部由作者本人执行 |

---

## 5. 归档与复现

- 每个 P0 实验建独立 `experiment/EXP-000N_*/`，含 `brief.md`、`run_matrix.json`、`source_hashes.json`、`execution-report.md`、结果 JSON/CSV —— 沿用现有工程模式。
- 冻结协议：seed 固定、预算固定、source hash 记录；结果可重跑核对。
- 提交信息用作者匿名身份，双盲期仓库保持私有。
