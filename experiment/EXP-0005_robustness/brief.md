# EXP-0005 brief — 5 seeds 主表 + C4 噪声鲁棒性（冻结 2026-12-07 20:45）

## 来源与授权
用户 2026-12-07 "继续"，承接上轮建议的两项低成本补强：噪声鲁棒性 + 3→5 seeds。
这是 v4 投稿主线（CMAME/JCP），不是 I04 独立研究线。v4 立场不变：结构约束可靠施加已知对称，不宣称自动发现。

## 目标与判定（事前写定，不事后改）

### A. 主表扩到 5 seeds
- 4 案例 × seeds {0,1,2,3,4} = 20 条。原 0/1/2 已存在，本轮新增 seed 3/4 共 8 条。
- 复用 `method.pipeline.run_case`，teacher/distillation/finetune 预算与 seed 0/1/2 完全相同。
- 判定：不设显著性检验（seed 非独立重复）。报告 (1) 5 seeds 的 mean±std；(2) 每个案例上 struct sym-res < plain 的 seed 数；(3) struct vs plain 的 MSE 改善方向在 5 seeds 中是否一致。
- 若某 seed 出现与 3-seed 版本方向相反的结论，如实报告，不删 seed。

### B. C4 压力场噪声鲁棒性
- 案例：C4（真实 SEM Darcy），只在**训练标签** Y 上注入高斯噪声，held-out (Xt,Yt) 与 transfer (X2,Y2) 保持干净——这是"训练数据带噪、评估数据干净"的标准鲁棒性设定。
- 噪声水平：相对训练标签标准差 σ=1%、σ=5%（noise_level × std(Y_clean)），加性高斯，rng 固定 seed=777 保证可复现。
- 每个噪声水平 × 3 seeds {0,1,2} = 6 条；复用同一 `run_case`，只替换 case_fn 返回的 Y。
- 对照：干净 C4 的 3 seeds（来自 A 的 seed 0/1/2）作为 noise=0 基线。
- 判定（事前）：
  1. 结构约束的 sym-res 优势在噪声下保持：每个噪声水平下 ≥2/3 seeds 满足 sym_res_struct < sym_res_plain；
  2. held-out MSE 不因结构约束系统性变差：每个噪声水平下 struct_mse ≤ plain_mse × 1.10 的 seed 数 ≥2/3；
  3. 若任一条不满足，写为"噪声下优势减弱/失效"，不解释为方法全面鲁棒。
- 边界：只测 C4 训练标签噪声；不测输入坐标噪声、不测分布外噪声、不测其他 3 个案例。

## 输入/代码版本
- venv: `scientist-world-demo/fmip-env/.venv`（torch 2.2.2 / numpy 1.26.4）
- 源码哈希：`source_hashes.json`
- 原始 12 条备份：`full_results.backup_12.json`；原 3-seed 汇总备份：`summary.backup_3seeds.md`

## 预算
- 20 条主表（8 条新增）+ 6 条噪声 = 14 个新条件；单条件约 6–15 s，合计 <10 min。
- 输出：`results/raw/full_results.json`（扩展到 20 条）、`noise_results.json`、`results/summary.md`（重算 5 seeds）、`noise_report.md`。

## 不做的事
- 不重跑 W-RM 基线（EXP-0004 已完成）。
- 不改 I04 结论、不做带符号 R、不碰 EXP-0001～0004 原始记录。
- 不投稿、不做外部通信、不上云 GPU。
