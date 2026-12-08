# EXP-0004 · W-RM 基线首次实现（官方聚类协议）

日期：2026-12-07。触发：用户选②——按官方 average + euclidean + δ=0.1 实现并重跑 W-RM 基线，替换 manuscript_v4 §2.1 的 Ward 描述。

## 背景与问题定性

manuscript_v4 §2.1 / §3.2 / contribution 1 声称实现了 Ψ-NN 式权重关系矩阵（W-RM）基线，与 S-RM 对比。核查发现：`method/pipeline.py` 中 W-RM 仅有 `w_support = C.hac_labels(w_feat, k=2)  # reported qualitatively only`，**未构建权重共享学生、未 finetune、未评估**；`results/raw/full_results.json` 12 条记录无任何 W-RM 字段。即：论文声称的基线此前不存在。本实验是首次实现，不是参数替换重跑。

## 事前协议（冻结，不事后改）

1. **聚类协议**：对蒸馏学生末层权重 \|W\| 的行做 HAC，average linkage + Euclidean。两档截断：
   - OFFICIAL：固定 δ=0.1（原文 Fig.5b 图注 / SI 算法）。
   - CALIBRATED：maxclust K∈{2,4,8}。理由：诊断显示 δ=0.1 在本项目 width=32/250-epoch 学生上产生 32 簇（每权重自成一类，等于无结构），原文 δ 在更大网络/更长训练上标定，不可直接迁移；校准档用于真正检验权重共享机制。
2. **公平对比**：与 S-RM 完全相同的 teacher、蒸馏 schedule（250 epochs）、student width=20、finetune 预算（300 epochs）、3 seeds {0,1,2}、4 个 PDE 案例。唯一差异：重构学生的约束来源——W-RM 用权重共享组，S-RM 用谱模态导出的硬对称约束。
3. **权重共享实现**：同簇权重行绑定为同一可训练参数（PyTorch parameter tying），簇间独立。**关键公平性约束：W-RM 学生不加任何硬对称约束**——硬对称是 S-RM 的机制，若加入则 W-RM 变成伪装的 S-RM，对比失效。Ψ-NN 的原始主张正是"权重关系本身诱导结构"。符号反转/置换关系的完整 R 语义因官方 `pic_parameter.ipynb` 不可得而无法逐行复现，此为已知局限，须写入报告。
   - smoke 期发现并修正：初版误加 parity 约束，sym-res=0.00634 与 S-RM 的 0.00633 几乎相同；去掉后 sym-res=0.029–0.039，对照才成立。此修正记入 issues.md。
   - 蒸馏学生宽度：W-RM 分支用 width=20（与重构学生同宽，否则簇标签无法绑定到行），S-RM 分支用 width=32。teacher 与 250-epoch 预算相同。此为协议差异，须写入报告。
4. **指标**：sym-res、held-out MSE、transfer MSE、parameter count、簇数、compression。

## 判定规则（事前）

- 若 W-RM 在 4 案例的 sym-res 与 held-out MSE 上均不优于 plain，且 S-RM 优于 W-RM → 支持"表示空间重要"，论文主张加强。
- 若 W-RM 与 S-RM 同量级 → 论文主张改为"两种表示均可，谱空间在对称性上更直接"，须改 Abstract。
- 若 W-RM 反超 S-RM → 论文核心主张被推翻，须重写定位。
- 无论结果方向，OFFICIAL 档若退化（簇数≈权重行数）须如实标注为"协议不可迁移"，不得用校准档结果冒充官方结果。

## 预算

4 cases × 3 seeds × 4 截断档 = 48 次重构+finetune；复用现有 teacher/distill 逻辑，单次约数秒，总预算 < 30 分钟。
