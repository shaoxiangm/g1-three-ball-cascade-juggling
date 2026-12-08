# Unitree G1 三球级联杂耍

G1 上半身锁腰，双臂通过 Dex3-1 三指手与沙球的 MuJoCo 原生接触完成级联。控制器使用解析抛物线先验和六自由度笛卡尔逆运动学，课程学习依次训练单臂单球、双臂交接单球，再尝试三球残差 PPO。展示版使用零残差先验、侧置喂球器和 realistic 电驱。

## 验收里程碑

| 版本 | 配置 | 掉球率 | 验收结果 |
|---|---|---:|---|
| [R010](docs/ai/rounds/R010_report.md) | Phase 1 学习策略 | 0% | 连续达标接回 10 次，平均落点误差 0.72 cm |
| [R014](docs/ai/rounds/R014_report.md) | Phase 2 学习策略 | 0% | 10/10 局跑满，交替接回率 89.8% |
| [R016](docs/ai/rounds/R016_report.md) | Phase 3 零残差，`steady + ideal` | 10% | 9/10 局跑满，零空中碰撞，最长级联 449 步 |
| [R018](docs/ai/rounds/R018_report.md) | Phase 3 零残差，`feeder + realistic` | 0% | 10/10 局跑满，零空中碰撞，每局连续级联 412 步 |

Phase 3 使用种子 100–109，每局最多 500 步。R016 的初始 XY 扰动为逐轴 ±0.30 mm。R018 的掌中球初始 XY 扰动为 ±0.03 mm，第三球由喂球器托杯定位。[逐种子输出](results/g1_r018_showcase/feeder_realistic.md)

R017 从 Phase 2 迁移到 Phase 3 时出现负迁移。新增 300 万步训练后，最佳检查点在固定十种子中 0/10 局跑满，8/10 局掉球，2/10 局出现空中碰撞，表现低于 R016 零残差基线。[R017 报告](docs/ai/rounds/R017_report.md)

## 四阶段演示

每段为种子 100 的 10 秒回放。

| R010 · 单臂单球 | R014 · 双手交替抛接 |
|---|---|
| <img src="results/figures_videos/R010_phase1_single_arm.gif" alt="R010 单臂单球抛接" width="360"> | <img src="results/figures_videos/R014_phase2_alternating.gif" alt="R014 双手交替抛接" width="360"> |
| **R016 · 三球级联** | **R018 · 侧置喂球器起手** |
| <img src="results/figures_videos/R016_phase3_steady_ideal.gif" alt="R016 正面机位三球级联" width="360"> | <img src="results/figures_videos/R018_phase3_feeder_realistic.gif" alt="R018 前侧机位喂球起手和三球级联" width="360"> |

## 安装与复现

在 Windows PowerShell 的仓库根目录执行。使用 Python 3.13。

```powershell
py -3.13 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode steady --motor-profile ideal --baseline zero --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --episodes 10
```

## 双机位展示

分别执行，关闭当前窗口后再打开下一机位。每条命令播放种子 100 的一局。

```powershell
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_lab_34 --render --episodes 1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_front --render --episodes 1
```

`results/` 收录 Markdown、CSV、JSON 实验证据，以及 R010 和 R014 的最佳权重与配套归一化文件。发布前运行 `python scripts/check_release.py` 检查暂存区与可达历史的凭据迹象和 50 MB 单文件限制。
