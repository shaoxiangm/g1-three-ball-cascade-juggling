# 03 当前状态

- 最后更新：2026-12-08（Asia/Singapore）
- 当前轮次：R016 · Phase 3 纯物理基线修复

## 当前系统

- G1 上半身、双臂三指、三阶段 Gymnasium 环境及 MuJoCo 原生渲染已完成。环境和演示共用六自由度逆运动学与三指阻抗，球和手仅通过 MuJoCo 物理接触交互。[G1 移植报告](rounds/R004_report.md)
- 三阶段统一为 48 维观测和 6 维米制残差，各轴为 ±0.05 m。Phase 1 屏蔽右臂残差。Phase 2 保留开局位置 ±0.02 m 和线速度 ±0.05 m/s 的逐轴扰动。正式种子为 100–109，每局最多 500 步。
- Phase 3 使用外接内抛的级联先验。开局两颗在飞球分别在 0.223 s 和 0.446 s 后到达对侧接球平面。两颗均未被手承托的球发生空中接触时，立即终止并计 −5.0。

## 训练与验收

- **Phase 1 策略 PASS。** R010 的 45 万步最佳检查点掉球率 0%，最长连续达标接回 10 次，平均落点误差 0.0072 m，平均相对峰值 0.377 m。[R010 报告](rounds/R010_report.md)
- **Phase 2 策略 PASS。** R014 的新增 75 万步最佳检查点掉球率 0%，交替接回率 89.8%，最长连续达标接回 9 次，平均落点误差 0.0217 m，平均相对峰值 0.651 m。课程迁移使用 `results/g1_ppo_r014_phase2_final/best_model.zip` 及同目录 `vec_normalize.pkl`。[R014 报告](rounds/R014_report.md)
- **Phase 3 纯物理基线 PASS。** R016 固定十种子空中碰撞 0/10，最长无碰撞级联 449 步，十局均超过 50 步。九局跑满 500 步，种子 109 在连续级联 75 步后于第 128 步掉球。整组掉球率 10%。[R016 报告](rounds/R016_report.md)
- **Phase 3 学习策略未通过。** R015 的最佳与最终模型在当时环境中掉球率均为 100%，最长无碰撞级联 0 步。R016 仅验证零残差先验，未运行 PPO。[R015 报告](rounds/R015_report.md)

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --baseline zero --episodes 10
```

[历史实验与验收规范](04_EXPERIMENTS.md) · [R016 十种子评估表](../../results/g1_r016_phase3_baseline/evaluation.md)
