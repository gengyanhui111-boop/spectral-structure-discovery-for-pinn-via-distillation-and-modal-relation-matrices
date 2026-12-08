# EXP-0004 · W-RM 基线首次实现与对照

日期：2026-12-07 20:45。授权：用户选②（按官方 average + euclidean + δ=0.1 实现并重跑 W-RM 基线，替换 manuscript_v4 §2.1 的 Ward 描述）。

## 1. 为什么这是"首次实现"而非"重跑"

核查确认：manuscript_v4 §2.1 / §3.2 / contribution 1 声称的 W-RM 基线此前并不存在。`method/pipeline.py` 中 W-RM 仅为 `w_support = C.hac_labels(w_feat, k=2)  # reported qualitatively only`，无权重共享学生、无 finetune、无评估；`results/raw/full_results.json` 12 条记录无任何 W-RM 字段。本实验从零实现该基线，此事实须在稿件修订说明中如实陈述。

## 2. 协议与偏离

- 聚类：HAC average + Euclidean，作用于蒸馏学生末隐藏层权重的绝对值 \|W\| 的行。
- 两档截断：OFFICIAL（δ=0.1，原文 Fig.5b 图注）；CALIBRATED（K∈{2,4,8}）。
- δ=0.1 在本项目 width=20 蒸馏学生上产生 20/20 簇（每权重自成一类，等于无绑定）——原文 δ 在更大网络/更长训练上标定，不可直接迁移。OFFICIAL 档如实报告为"协议不可迁移"，不以校准档结果冒充。
- W-RM 重构学生**仅权重绑定，无硬对称约束**；硬对称是 S-RM 的机制，提前加入会使 W-RM 变成伪装的 S-RM（smoke 期已发现并修正，见 issues.md）。
- W-RM 蒸馏学生 width=20（S-RM 为 width=32）以便簇标签绑定到重构学生；teacher 与 250-epoch 蒸馏预算相同。此为协议差异，限制结论强度。
- 完整 R 语义（符号反转、行置换）未实现：官方 `pic_parameter.ipynb` 不在仓库，无法逐行复现。因此本基线检验的是"同簇权重绑定"这一 W-RM 核心机制，不等同于完整 Ψ-NN。
- 4 cases × 3 seeds × 4 截断档 = 48 条记录，全部 exit=0，墙钟 72 秒。

## 3. 结果

### 3.1 官方档退化确认

4 案例 × 3 seeds 的 OFFICIAL 档均为 20 簇 = 权重行数，`tie_reduction=0`。δ=0.1 在本设置下不产生任何权重共享，实质上退化为无约束学生。

### 3.2 校准档（K4）与 S-RM、plain 的三方对照

| Case | sym-res plain | sym-res W-RM(K4) | sym-res S-RM | MSE plain | MSE W-RM(K4) | MSE S-RM |
|---|---:|---:|---:|---:|---:|---:|
| C1 Burgers | 0.0434 | **0.0392** | 0.0063 | 0.00288 | 0.00287 | 0.00301 |
| C2 Poisson disk | 0.6489 | 1.3100 | **0.0000** | 0.04874 | 0.08642 | **0.00324** |
| C3 wave | 0.0970 | 0.1171 | **0.0113** | 0.00883 | 0.01003 | **0.00051** |
| C4 SEM Darcy | 0.1037 | 0.2114 | **0.0000** | 0.00131 | 0.00158 | **0.00025** |

W-RM(K4) 在 4/4 案例的对称残差均高于 S-RM；在 C2/C3/C4 甚至高于 plain（权重绑定破坏了而非恢复了对称性）。C1 上 W-RM 与 plain 几乎相同（0.0392 vs 0.0434），但 S-RM 仍低一个量级（0.0063）。K2/K8 档结论同向（见 analysis_wrm.md 完整表）。

### 3.3 判定

事前规则：S-RM 在 4/4 案例 sym-res 低于 W-RM → 支持"表示空间重要"，论文主张加强。本实验结果满足该条件。

## 4. 局限（须写入稿件）

1. W-RM 是简化实现：仅同簇权重绑定，无符号反转/置换的完整 R 语义。不能宣称"Ψ-NN 方法无效"，只能说"在本实现下，权重绑定不能诱导目标对称性"。
2. W-RM 与 S-RM 的蒸馏学生宽度不同（20 vs 32），尽管 teacher 与预算相同。
3. 权重绑定在 C2/C4 上反而恶化 sym-res——这是真实负面结果，须如实报告，不可隐去。
4. OFFICIAL 档 δ=0.1 退化，说明论文的"following Ψ-NN"措辞必须修正为"inspired by Ψ-NN, with adapted clustering protocol"。

## 5. 对论文的具体影响

- §2.1 必须改：Ward → average + Euclidean；δ=0.1 改为 adapted protocol + 退化说明；声称的 baseline 从"已实现"变为"本稿首次实现并报告"。
- Contribution 1 现在名副其实，可补一句 W-RM vs S-RM 的对照结果。
- Abstract 可加一句：W-RM 权重绑定在 4/4 案例未能诱导对称性，而 S-RM 硬约束做到了——直接支撑"representation matters"。
- 新增一张表（本稿 §4.x）：三方对照。

## 6. 产物

`brief.md`（冻结协议）、`issues.md`（问题记录）、`run_wrm.py`（实现）、`run.log`（执行日志）、`wrm_results.json`（48 条原始记录）、`analyze_wrm.py`（分析）、`analysis_wrm.md`（完整表格）、本执行报告。
