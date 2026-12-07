# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R011 · Phase 2 双手交替抛接训练
- R004 工业臂基线：`57776b1`
- G1 验证代码：`bfd5873`

## 完成情况

- **G1 上半身、三阶段训练与原生渲染 · Completed**。演示和 Gymnasium 环境共同加载 `src/assets/juggler.xml`，共用 G1 六自由度任务空间逆运动学、肘部姿态参考和三指阻抗。
- 骨盆固定于 0.85 m，腰部固定，场景含双臂及三指手共 28 个关节驱动。视觉网格关闭碰撞，手部使用透明原始碰撞体，演示场景的等式约束数为 0。
- [已验证] G1 纯物理演示运行 10 s，接回 34 次，无掉球、空中碰撞或节拍偏差。Phase 1–2 备用球停放。
- [已验证] PPO 64 步短跑保存并重新加载最佳检查点及同目录观测归一化统计。Phase 3 单局原生录屏评估自动退出。零动作基线和短跑检查点都未达到 Phase 3 策略通过阈值。
- 十种子正式评估使用 `--episodes 10`。三局为 CLI 默认值。

## 课程训练

- [已验证] Phase 1 完成 500,000 步。最佳回报模型的十种子评估为 FAIL，平均峰值 1.355 m、落点误差 0.451 m、掉球率 100%、最长连续接回 0 次。
- Phase 2 和 Phase 3 暂停，后续训练等待 Phase 1 通过。检查点和评估位于 `results/g1_ppo_20261207_162722_083/phase1`。详见 [R005 报告](rounds/R005_report.md)。


- [已验证] R006 完成 150,000 步。最佳和最终模型在十种子上均未起抛或接回，掉球率为 0%，正式验收为 FAIL。最佳检查点来自 25,000 步。详见 [R006 报告](rounds/R006_report.md)。
- R006 产出位于 `results/g1_ppo_r006_sprint/phase1`。Phase 2、Phase 3 和追加训练等待用户确认。


- [已验证] R007 完成 200,000 步，最佳与最终模型均在十种子上每局起抛一次，接回为零。最佳模型平均相对峰值 0.249 m、平均落点误差 0.422 m、掉球率 60%，验收 FAIL。
- Phase 1 的验收平均相对峰值为 Δz ≥ 0.28 m（世界坐标 1.202 m）。Phase 2 和 Phase 3 暂停。产出位于 `results/g1_ppo_r007_sprint/phase1`。详见 [R007 报告](rounds/R007_report.md)。


- **R008 接口为 48 维观测、6 维动作。** 观测追加预测落点 XY。单球下落时限制接球手的目标 XY。R007 及更早的 46 维检查点不能直接载入。
- [已验证] R008 完成 200,000 步。最佳检查点在十种子上稳定接回 10 次，落点误差 0.031 m，平均相对峰值 0.114 m，掉球率 30%，无达标接回，验收 FAIL。结果位于 `results/g1_ppo_r008_sprint/phase1`。[R008 报告](rounds/R008_report.md)。


- [已验证] R009 完成 250,000 步。最佳模型平均相对峰值 0.057 m、达标接回 0 次。最终模型平均相对峰值 0.323 m、达标接回 0 次，高度目标通过、接回目标未通过。
- 阶跃奖励试验中的单球硬边界为 ±0.25 m，目标距落点超过 0.10 m 时线性扣分。产出位于 `results/g1_ppo_r009_sprint/phase1`。Phase 2、Phase 3 未启动。[R009 报告](rounds/R009_report.md)。


- **R009 Phase 1 接口为 48 维观测、3 维米制残差。** 解析先验负责物理接抛，Phase 2–3 仍为 48/6。
- [已验证] 残差短跑完成 200,000 步。最终模型十种子共达标稳定接回 47 次、最长连续 7 次、平均相对峰值 0.525 m、掉球率 50%，正式验收 FAIL。零残差先验为 19 次接回、掉球率 100%。[残差报告](rounds/R009_residual_report.md)。


- **R010 当前统一接口为 48 维观测、6 维米制残差，范围 ±0.05 m。** Phase 1 屏蔽右手残差。已验证最佳检查点和归一化文件可加载到 Phase 2、Phase 3，并推进一步推理。
- **Phase 1 正式验收 PASS。** 正式训练 500,000 步，45 万步最佳检查点固定十种子掉球率 0%，最长连续达标接回 10 次，平均落点误差 0.0072 m，平均相对峰值 0.377 m。最终模型掉球率 30%，验收 FAIL。
- R011 的 Phase 2 起始检查点为 `results/g1_ppo_r010_phase1_full/best_model.zip` 及同目录归一化统计接续。[R010 报告](rounds/R010_report.md)。


- **Phase 2 正式验收 FAIL。** 从 R010 的 45 万步最佳模型新增训练 100 万步。最佳检查点固定十种子交替接回率 88.0%、最长连续达标接回 10 次、平均落点误差 0.0216 m、平均相对峰值 0.489 m，掉球率 40% 超过 10% 阈值。
- 最终模型的交替接回率为 89.0%，掉球率同为 40%。Phase 3 暂停。输出位于 `results/g1_ppo_r011_phase2_full`。[R011 报告](rounds/R011_report.md)。

## 复跑

```powershell
python scripts/fetch_g1_assets.py
python -m experiments.demo_juggling --headless --seconds 10 --verify-cascade
python -m experiments.smoke_all_phases
python -m src.eval --phase 3 --render --episodes 1
```

[共享 G1 运动学](../../src/controllers/g1_kinematics.py) · [R004 报告](rounds/R004_report.md)
