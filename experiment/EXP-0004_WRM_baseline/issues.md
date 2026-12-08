# EXP-0004 问题记录

## 2026-12-07 20:38 · 论文声称的 W-RM 基线此前不存在

- `method/pipeline.py` 中 W-RM 仅为 `w_support = C.hac_labels(w_feat, k=2)  # reported qualitatively only`，无重构学生、无 finetune、无评估。
- `results/raw/full_results.json` 12 条记录无任何 W-RM 字段；`results/summary.md` 与 manuscript_v4 所有表格均为 plain vs structured（S-RM）。
- 结论：manuscript_v4 §2.1 / §3.2 / contribution 1 声称的基线是空头支票。本实验为首次实现，须如实写入报告与稿件修订说明，不得表述为"重跑"。

## 2026-12-07 20:40 · smoke 维度错误

- 初版从 width=32 蒸馏学生提 32 个簇标签，绑定到 width=20 重构学生 → RuntimeError（32 vs 20）。
- 修正：W-RM 分支蒸馏 width=20 学生。teacher 与 250-epoch 预算不变；与 S-RM 的 width=32 蒸馏学生构成协议差异，须写入报告。

## 2026-12-07 20:42 · smoke 公平性错误（关键）

- 初版 build_tied 给 W-RM 学生加了 parity 硬约束，sym-res=0.00634，与 S-RM 的 0.00633 几乎相同——W-RM 变成伪装的 S-RM，对比失效。
- 修正：W-RM 学生去掉所有硬对称，仅保留权重绑定。修正后 C1 sym-res=0.029–0.039，对照成立。
- 这是本实验最关键的公平性控制，须写入报告。

## 2026-12-07 20:35 · 官方 δ=0.1 不可迁移

- 诊断：width=20 蒸馏学生上，|W| 行成对距离中位数约 0.4–0.5，δ=0.1 远小于最小成对距离 → 20/20 簇（无绑定）。
- 原文 δ=0.1 在其更大网络/更长训练上标定。OFFICIAL 档如实标注为"协议不可迁移"，CALIBRATED 档（K2/K4/K8）用于真正检验机制，二者不得混报。
