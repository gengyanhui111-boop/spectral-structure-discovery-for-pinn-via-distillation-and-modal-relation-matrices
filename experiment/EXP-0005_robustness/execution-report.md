# EXP-0005 execution report — 5 seeds 主表 + C4 噪声鲁棒性

**日期** 2026-12-07 | **状态** 完成，14/14 新条件 exit=0 | **墙钟** 2 m 44 s | **预算** <15 min

## 1. 做了什么

承接上轮建议的两项低成本补强，按 Light-Science 流程先冻结 `brief.md` / `run_matrix.json` / `source_hashes.json`，再执行：

- **A. 主表扩到 5 seeds**：4 案例 × seeds {0,1,2,3,4}，新增 8 条（seed 3/4），复用 `method.pipeline.run_case`，预算与 seed 0/1/2 完全相同。`results/raw/full_results.json` 从 12 条扩到 20 条。
- **B. C4 训练标签噪声鲁棒性**：σ=1%、5% 加性高斯（相对训练标签 std，rng=777），× seeds {0,1,2} = 6 条。**只扰动训练标签**；held-out (Xt,Yt)、transfer (X2,Y2) 和输入坐标完全未动。smoke 已验证（σ=0.02092，max|Δ|=0.04787，held-out identical=True）。

## 2. 主要结果

### A. 5 seeds 主表

| Case | sym plain → struct | sym 优势 n/5 | MSE gain (5-seed mean) | MSE 方向 n/5 |
|---|---|---:|---:|---:|
| C1 Burgers | 0.0455 → 0.0063 | 5/5 | +1.5% | **1/5** |
| C2 Poisson | 0.6646 → 0.0000 | 5/5 | +92.9% | 5/5 |
| C3 wave | 0.1021 → 0.0113 | 5/5 | +93.0% | 5/5 |
| C4 Darcy | 0.1400 → 0.0000 | 5/5 | +81.0% | 5/5 |

**对称性优势在 20/20 条记录上保持**，与 3-seed 版本同量级（各案例 sym gain 变化 <3 个百分点）。

**C1 的精度方向必须说清**：逐 seed gain 为 −7.4 / −4.0 / −1.5 / −0.6 / **+18.4**%，5-seed 均值 +1.5% 被 seed 4 单一正值拉正；4/5 seeds 仍是 struct 略差。新增 seed 3/4 没有形成稳定反转，原稿"C1 held-out MSE 略差"的结论保留，但应改述为"5 seeds 下方向不一致（4/5 为负，均值近零）"，不能写成"C1 也有精度改善"。

### B. 噪声鲁棒性（事前规则全部 PASS）

| 噪声 | sym struct<plain | MSE struct≤plain×1.10 | mean sym gain | mean MSE gain |
|---:|---:|---:|---:|---:|
| 1% | 3/3 | 3/3 | +100.0% | +84.0% |
| 5% | 3/3 | 3/3 | +100.0% | +75.3% |

6/6 条件下 struct 的 sym-res 精确为 0（硬对称约束的直接结果），held-out MSE 全部优于 plain，且随噪声升高增益仅小幅下降。C4 的结构约束在训练标签带噪时保持有效。

## 3. QC / 偏离 / 边界

- 14/14 exit=0，无 error 记录；20 条主表记录 case/seed 对无重复无遗漏。
- 噪声只加训练标签，不是"训练与测试同分布带噪"；只在 C4 上做，C1/C2/C3 未测——论文表述必须限定为 "on C4"。
- noise σ 按训练标签 std 定标（1%→0.0042、5%→0.0209），不是绝对压力单位。
- 5 seeds 非独立统计重复，报告 mean±std，不报 p 值。
- C1 的 5-seed MSE 均值与"方向"分离报告，避免用均值掩盖 4/5 为负。
- 未改 W-RM 基线（EXP-0004）、未碰 I04 研究线、未动 EXP-0001～0004 原始记录。
- 未投稿、无外部通信、未上云 GPU。

## 4. 复跑方法

```bash
PY=/Users/gyh/WorkBuddy/2026-12-04-18-33-11/scientist-world-demo/fmip-env/.venv/bin/python
$PY Experiment/EXP-0005_robustness/run_exp0005.py main   # 追加 seed 3/4
$PY Experiment/EXP-0005_robustness/run_exp0005.py noise  # 6 条噪声
$PY Experiment/EXP-0005_robustness/analyze_exp0005.py    # 判定
$PY scripts/analyze.py                                    # 重算 summary.md
```

## 5. 证据位置

- 原始：`results/raw/full_results.json`（20 条）、`Experiment/EXP-0005_robustness/noise_results.json`（6 条）
- 备份：`full_results.backup_12.json`、`summary.backup_3seeds.md`
- 分析：`analysis_exp0005.md`、`results/summary.md`
- 日志：`main.log`、`noise.log`
