# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R006 · Phase 1 奖励修复与短跑
- R004 工业臂基线：`57776b1`
- G1 验证代码：`bfd5873`

## 完成情况

- **G1 上半身、三阶段训练与原生渲染 · Completed**。演示和 Gymnasium 环境共同加载 `src/assets/juggler.xml`，共用 G1 六自由度任务空间逆运动学、肘部姿态参考和三指阻抗。
- 骨盆固定于 0.85 m，腰部固定，场景含双臂及三指手共 28 个关节驱动。视觉网格关闭碰撞，手部使用透明原始碰撞体，演示场景的等式约束数为 0。
- [已验证] G1 纯物理演示运行 10 s，接回 34 次，无掉球、空中碰撞或节拍偏差。三阶段观测/动作保持 46/6 维，Phase 1–2 备用球停放。
- [已验证] PPO 64 步短跑保存并重新加载最佳检查点及同目录观测归一化统计。Phase 3 单局原生录屏评估自动退出。零动作基线和短跑检查点都未达到 Phase 3 策略通过阈值。
- 十种子正式评估使用 `--episodes 10`。三局为 CLI 默认值。

## 课程训练

- [已验证] Phase 1 完成 500,000 步。最佳回报模型的十种子评估为 FAIL，平均峰值 1.355 m、落点误差 0.451 m、掉球率 100%、最长连续接回 0 次。
- Phase 2 和 Phase 3 暂停，后续训练等待 Phase 1 通过。检查点和评估位于 `results/g1_ppo_20261207_162722_083/phase1`。详见 [R005 报告](rounds/R005_report.md)。


- [已验证] R006 完成 150,000 步。最佳和最终模型在十种子上均未起抛或接回，掉球率为 0%，正式验收为 FAIL。最佳检查点来自 25,000 步。详见 [R006 报告](rounds/R006_report.md)。
- R006 产出位于 `results/g1_ppo_r006_sprint/phase1`。Phase 2、Phase 3 和追加训练等待用户确认。

## 复跑

```powershell
python scripts/fetch_g1_assets.py
python -m experiments.demo_juggling --headless --seconds 10 --verify-cascade
python -m experiments.smoke_all_phases
python -m src.eval --phase 3 --render --episodes 1
```

[共享 G1 运动学](../../src/controllers/g1_kinematics.py) · [R004 报告](rounds/R004_report.md)
