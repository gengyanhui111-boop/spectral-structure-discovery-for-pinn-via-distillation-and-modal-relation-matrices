# SpeRM → Nature Communications 冲刺工作流程

**日期** 2026-12-10 | **目标** 冲 NC | **模式** 证据线 + 稿件线并行
**原则** 证据线（P0）决定能否投 NC，先行；稿件线（叙事/结构/格式）同步推进；投稿动作由作者本人拍板。
**归档** 所有计算代码与结果提交至 GitHub 私有仓库 `spectral-structure-discovery-for-pinn-via-distillation-and-modal-relation-matrices`。

---

## 执行状态更新（2026-12-10）

| 阶段 | 状态 | 说明 |
|---|---|---|
| P0-A 真实 PDE（C5） | ✅ 完成 | EXP-0007：独立高斯源 Darcy，无闭式解；sym-res 5/5→0，MSE 增益 +16.7%（4/5），蒸馏 4/5 有害；数值断言全过 |
| P0-B representation 机制 | ✅ 完成 | EXP-0008：奇偶谱纯度 0.995–0.999，权重反配对 ≈0.4；旋转案例较弱（C2 0.62）如实标注 |
| 数值正确性验证 | ✅ 完成 | EXP-0006：SEM 散度/压力规范/对称性 + 三案例结构标签，15/15 PASS |
| 阶段1 叙事改造 | ✅ 完成 | NC 稿标题 11 词、摘要 194 词无引用、引言结尾主张链、Discussion 首段机制框架 |
| 阶段2 结构改造 | ✅ 部分完成 | 章节顺序改 Introduction→Relation→Results→Discussion→Methods→声明（\ref 自动编号）；去 Conclusion；**图表数 8图+9表=17 仍超 NC 的 ≤10** |
| 阶段3 跨文件同步 | ✅ 完成 | md 版同步、cover_letter_NC.md、supplementary 引用改为指向随稿数据 |
| 阶段4 编译校验 | ✅ 完成 | NC 稿 17 页 0 overfull/0 undefined；CMAME 稿 16 页 0 overfull/0 undefined，P0-1/2/3 全关 |
| 归档 GitHub | ✅ 完成 | commit c620773 已推送私有仓库，22 文件 |
| **投稿决策** | ⏳ 待拍板 | 见下 |

### 仍需处理的两项（不阻稿，但影响 NC 命中率）

1. **Display items 超限（P1，格式）**：当前 17 个（8 图 + 9 表），NC 硬限 ≤10。建议把 fig:distill、fig:sem 移入 Supplementary（数据已在 Table 4/6），并把 Table 5/7 转为正文文字。未强行执行是为了不损害核心图表证据——需你确认后再做。
2. **CMAME 版参考文献顺序（P1）**：31/33 引用未按首次出现顺序，Elsevier 排版阶段通常自动重排，不致命，未改。

### 关键事实澄清（读官方代码后）

- Ψ-NN 官方代码在 `literature/Psi-NN-main/`（Apache 2.0，DOI 一致），蒸馏为 soft-label MSE——论文描述正确。
- 关系矩阵的聚类 notebook（`pic_parameter.ipynb`）README 引用但未随仓库分发——论文"official extraction notebook is not distributed"表述正确。
- 官方 `PsiNN_burgers.py` 用 ± 配对硬编码奇偶结构，佐证"结构族由案例固定、依赖 tanh 符号机制"。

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

---

## 7. 投稿就绪状态（2026-12-10，目标 Nature Communications）

### 7.1 格式硬指标（全部达标）

| 指标 | NC 要求 | 当前 |
|---|---|---|
| 标题词数 | ≤15 | 11 |
| 摘要词数 | ≤200，无引用 | 194，无引用 |
| 章节顺序 | Intro → Results → Discussion → Methods | 已符合（含 Relation matrix 独立节） |
| 独立 Conclusion | 不允许 | 已删除，并入 Discussion |
| Display items | ≤10 | 10（6 图 + 4 表） |
| 图注词数 | ≤350/条 | 最长 140 |
| 参考文号 | 按首次出现顺序、括号内升序 | 已重排（33 条，全部被引） |
| Methods 位置 | Discussion 之后 | 已后置 |
| 正文词数 | 理想 ≤5000 | 约 4460（不含图/表/参考文献） |

### 7.2 正文 display items（10）

- Fig. 1 方法流程（W-RM vs S-RM 双分支）
- Fig. 2–5 C1 Burgers / C2 Poisson disk / C3 standing wave / C4 SEM Darcy 场图
- Fig. 6 结构约束的配对效应（per-seed sym-res + held-out MSE）
- Table 1 主结果（5 seeds，sym-res / MSE / 压缩比）
- Table 2 W-RM vs S-RM 对照（3 seeds）
- Table 3 C5 非制造 Darcy（5 seeds）
- Table 4 representation 机制（谱纯度 vs 权重反配对）

### 7.3 转移至补充材料（Supplementary Information）

- Supplementary Fig. 1 蒸馏消融（原 Fig. 7）
- Supplementary Fig. 2 SEM 分辨率研究（原 Fig. 8）
- Supplementary Table 1 跨参数迁移（原 Table 3）
- Supplementary Table 2 蒸馏消融数值（原 Table 4）
- Supplementary Table 3 求解器收敛（原 Table 5）
- Supplementary Table 4 各分辨率结构增益（原 Table 6）
- Supplementary Table 5 标签噪声鲁棒性（原 Table 7）
- Supplementary Note 1 参考解数值完整性（15/15 检查，含两处自查纠错）
- Supplementary Note 2 W-RM 的 faithful 边界（复现了什么、改了什么、没复现什么）
- Supplementary Note 3 复现入口与环境版本

### 7.4 本次修正的实质错误

1. C5 参考解写 $N_{\rm ref}=13$，代码实际为 15（`n_ref=16` 默认值）→ 已改。
2. C5 旋转残差写 $5.6\times10^{-15}$，实测 $1.7\times10^{-14}$ → 已改。
3. 封面信声称"为双盲审稿删去作者信息"——NC 为单盲，已改为"作者信息在投稿系统，如需双盲可提供匿名版"。
4. md 镜像版引用编号仍为旧序号（正文重排后不一致）→ 已按 key 映射全部重映射并升序化。

### 7.5 仍需用户本人完成（AI 不做）

- 投稿系统账号登录、作者信息/单位/ORCID/基金号录入
- 推荐审稿人名单、Cover letter 上传、Reporting Summary（若系统要求）
- 最终"Submit"按钮；查重与数据/代码仓库公开时机的确认
