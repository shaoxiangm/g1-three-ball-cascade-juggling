# 03 当前状态

- 最后更新：2026-12-08（Asia/Singapore）
- 当前轮次：R015 · Phase 3 三球级联全量训练

## 当前系统

- G1 上半身、双臂三指、三阶段 Gymnasium 环境及 MuJoCo 原生渲染已完成。环境和演示共用六自由度逆运动学与三指阻抗，球和手仅通过 MuJoCo 物理接触交互。[G1 移植报告](rounds/R004_report.md)
- 三阶段统一为 48 维观测和 6 维米制残差，各轴为 ±0.05 m。Phase 1 屏蔽右臂残差。R014 恢复 R012 物理与奖励，移除 R013 相邻步平滑罚分。
- Phase 2 开局球位和线速度各轴为均匀扰动 ±0.02 m 和 ±0.05 m/s。正式种子为 100–109，每局 500 步。

## 训练与验收

- **Phase 1 PASS。** R010 完成 500,000 步，45 万步最佳检查点掉球率 0%，最长连续达标接回 10 次，平均落点误差 0.0072 m，平均相对峰值 0.377 m。[R010 报告](rounds/R010_report.md)
- **Phase 2 PASS。** R014 从 R012 最佳模型新增 2,000,000 步。75 万步最佳检查点十局全部跑满，零掉球，交替接回率 89.8%，最长连续达标接回 9 次，平均落点误差 0.0217 m，平均相对峰值 0.651 m。
- 200 万步最终检查点掉球率 70%，未通过。Phase 3 的起始权重为 `results/g1_ppo_r014_phase2_final/best_model.zip` 及同目录 `vec_normalize.pkl`。[R014 报告](rounds/R014_report.md)
- **Phase 3 FAIL。** R015 从 R014 达标检查点新增 3,000,000 步。最佳和最终模型的十种子掉球率均为 100%，最长无碰撞级联均为 0 步。最佳模型来自新增 350,000 步，十局有 11 次达标跨手接回。
- Phase 3 的模型、归一化文件和零残差对照位于 `results/g1_ppo_r015_phase3_full`。[R015 报告](rounds/R015_report.md)

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r015_phase3_full/best_model.zip --episodes 10
```

[历史实验与验收规范](04_EXPERIMENTS.md) · [共享 G1 运动学](../../src/controllers/g1_kinematics.py)
