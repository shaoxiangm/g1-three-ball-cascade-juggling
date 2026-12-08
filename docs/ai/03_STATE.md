# 03 当前状态

- 最后更新：2026-12-08（Asia/Singapore）
- 当前轮次：R023 · Phase 3 无滑移前馈与带噪抛接

## 当前系统

- G1 上半身、双臂三指、三阶段 Gymnasium 环境及 MuJoCo 原生渲染已完成。环境和演示共用六自由度逆运动学与三指阻抗，球和手仅通过 MuJoCo 物理接触交互。[G1 移植报告](rounds/R004_report.md)
- 三阶段统一为 48 维观测和 6 维米制残差，各轴为 ±0.05 m。Phase 1 屏蔽右臂残差。Phase 2 保留开局位置 ±0.02 m 和线速度 ±0.05 m/s 的逐轴扰动。正式种子为 100–109，每局最多 500 步。
- Phase 3 使用外接内抛的级联先验。开局两颗在飞球分别在 0.223 s 和 0.446 s 后到达对侧接球平面。两颗均未被手承托的球发生空中接触时，立即终止并计 −5.0。

- Phase 3 展示默认使用双手持球和左侧纯接触喂球器起手，配合 realistic 电驱及双机位。历史启动可选 steady + ideal，保持 R016 原始起手。

## 训练与验收

- **Phase 1 策略 PASS。** R010 的 45 万步最佳检查点掉球率 0%，最长连续达标接回 10 次，平均落点误差 0.0072 m，平均相对峰值 0.377 m。[R010 报告](rounds/R010_report.md)
- **Phase 2 策略 PASS。** R014 的新增 75 万步最佳检查点掉球率 0%，交替接回率 89.8%，最长连续达标接回 9 次，平均落点误差 0.0217 m，平均相对峰值 0.651 m。课程迁移使用 `results/g1_ppo_r014_phase2_final/best_model.zip` 及同目录 `vec_normalize.pkl`。[R014 报告](rounds/R014_report.md)
- **Phase 3 纯物理基线 PASS。** R016 固定十种子空中碰撞 0/10，最长无碰撞级联 449 步，十局均超过 50 步。九局跑满 500 步，种子 109 在连续级联 75 步后于第 128 步掉球。整组掉球率 10%。[R016 报告](rounds/R016_report.md)
- **Phase 3 纯物理展示 PASS。** R018 默认展示配置十局全满，零掉球、零空中碰撞，每局连续级联 412 步。10 s 独立演示完成 28 次接回。本轮未启动 PPO。[R018 报告](rounds/R018_report.md)
- **R019 真实度回归通过。** L1 十条轨迹逐比特匹配 R018，仍为 10/10 满步。L2 轻、中、重三档均未跑满任一局。Mild 9/10 局发生空中碰撞。中度单因素中，物理与装夹漂移最早导致终止。保持噪声的微调未恢复级联。[R019 报告](rounds/R019_report.md)
- **R020 L1/L2 回归通过。** L3 加入异步延迟视觉、编码器测量噪声和重力卡尔曼估计。同轨迹配对回放中，滤波将落点 RMSE 从 64.024 降至 8.845 mm。三组 L3 闭环均为 0/10 满步，尚未恢复三球级联。[R020 报告](rounds/R020_report.md)
- **R021 加固 L1 通过。** Legacy 逐比特回归，加固 L1 同为 10/10 满步、零掉球、零碰撞，最小球心距 120.63 mm。L2/L3 仍为 0/10 跑满，掉球及碰撞与关节保护停机分别统计。[R021 报告](rounds/R021_report.md)
- **R022 加固 L1 通过，受扰动级联尚未恢复。** R018 legacy 逐比特一致。加固 L1 为 10/10 满步且零掉球、零碰撞，首 1.5 s 最小球心距 120.63 mm，最小关节余量 0.17157 rad。已移除预测限位停机。L2 Mild 为 1/10 碰撞，L3 Mild 为 0/10 碰撞，两档均无满步。[R022 报告](rounds/R022_report.md)
- **R023 无滑移 L1 通过，受扰动级联目标未达。** Legacy 逐比特匹配 R018。Hardened L1 10/10 满步、零掉球与碰撞，首轮最大落点误差 17.21 mm，前 1.5 秒最小球心距 120.34 mm。L2/L3 Mild 跑满分别为 0/10 和 0/10。[R023 报告](rounds/R023_report.md)
- **Phase 3 学习策略 FAIL。** R017 从 R014 最佳模型新增 3,000,000 步。新增 1,600,000 步的最佳模型独立复验为 0/10 局跑满 500 步、8/10 局掉球、2/10 局空中碰撞，最长无碰撞级联 0 步。[R017 报告](rounds/R017_report.md)

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m experiments.verify_throw_gate
& '.\.venv\Scripts\python.exe' -m experiments.compare_arch_recovery
```

[历史实验与验收规范](04_EXPERIMENTS.md) · [R016 十种子评估表](../../results/g1_r016_phase3_baseline/evaluation.md)
