# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R001
- R000 Git 基线：`3a15ab1`
- R001 验证代码：`97c9b6f`

## 完成情况

- **三阶段环境与评估基建 · Completed**。Phase 1–3 均使用 46 维观测和 6 维动作。Phase 1 锁定右臂，Phase 1–2 屏蔽停放球，Phase 3 激活三球。
- 正式验收使用固定种子 100–109，每局最多 500 步（10 s）。三阶段指标、聚合规则和阈值已登记。
- [已验证] 三阶段环境冒烟通过。Phase 1 零动作基线完成 10 局，按验收规则判为 FAIL。Phase 3 完成 64 步 PPO 冒烟并重新加载最佳检查点。两个 Windows 子进程并行采样通过，Phase 2 → Phase 3 续训保留了计步和观测统计。
- 正式策略训练与课程达标验收尚未启动。

## 关键文件

| 文件 | 作用 |
|---|---|
| [04_EXPERIMENTS.md](04_EXPERIMENTS.md) | 固定种子、指标定义和通过阈值 |
| [juggling_env.py](../../src/envs/juggling_env.py) | 三阶段共享的观测、动作与物理环境 |
| [eval.py](../../src/eval.py) | 固定种子评估和 Markdown 报表 |
| [train.py](../../src/train.py) | PPO、多进程采样、归一化和续训 |
| [R001_report.md](rounds/R001_report.md) | 验证命令、结果及边界 |

## 复跑

在项目根目录使用装有 `requirements.txt` 依赖的 Windows Python 3.13 环境。

```powershell
python -m experiments.smoke_all_phases
python -m src.eval --phase 1
python -m src.train --phase 3 --total-timesteps 64 --n-steps 32 --batch-size 16 --seed 0
```
