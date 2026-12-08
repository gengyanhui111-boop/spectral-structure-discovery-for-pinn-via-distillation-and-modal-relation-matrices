# EXP-0003 · teacher 收敛复核（冻结协议）

日期：2026-12-07 15:25。上游：EXP-0001 + EXP-0002 汇总后 teacher 10/15 收敛，5 个未过。本轮是 QC 修复，不是新科学假设；不修改前两轮原始记录。

## 1. 目的与判定

检验"2e4 步不足以让 teacher 收敛"这一技术解释。若 4e4 步后 5 个条件的 teacher 末段相对变化 <10%，则前两轮 ARI 结论不受"未收敛"质疑；若仍不收敛，则这 5 个条件的 ARI 不可用于科学判定，须在报告中排除或降权。

事前规则：
- **QC 通过**：teacher 末段相对变化 <0.10（与 EXP-0001/0002 同一判据）。
- **不因本轮改结论**：本轮只更新这 5 个条件的 teacher 收敛标记与对应指标；若 ARI 方向改变，作为新观测报告，不回写前两轮原始记录。

## 2. 冻结配置

| 项 | 值 |
|---|---|
| 重跑条件 | R01_s1234_tanh、R09_s42_relu2、C01_s2024_tanh、C05_s2024_relu2、C06_s2025_relu2（5 个） |
| run_id | V01–V05（新批次，不是重试同一 id） |
| teacher 步数 | 40000（从 20000 提高） |
| student 步数 | 20000（train_ratio=0.5，与其余 10 条件完全一致，保证可比） |
| seed / 激活 | 与对应原条件逐字相同 |
| 其他 | Laplace、31×31 训练、61×61 评估、lr 1e-4、CPU、同一 venv |

## 3. 相对官方代码的偏离（本轮新增）

EXP-0002 的 `run_one.py` 增加 `--train-ratio` CLI 参数，`write_config` 的 `train_ratio` 由参数控制（默认仍为 1，不改变其他行为）。`Module/`、`Config/`、`Database/` 未改。Smoke 验证：steps=200、ratio=0.5 → teacher loss CSV 200 行、student 100 行，参数生效。

## 4. 预算

5 条件顺序执行，单条件预计 10–11 min，墙钟上限 90 min，失败计入预算。

## 5. 复跑

```bash
cd Experiment/EXP-0003_convergence/code
MPLBACKEND=Agg <venv>/python run_one.py --run-id V01 --seed 1234 --activation tanh --steps 40000 --train-ratio 0.5 --grid 31 --outdir ../results
```
