# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R013 · 残差限幅与动作平滑

## 当前系统

- G1 上半身、双臂三指、三阶段 Gymnasium 环境及 MuJoCo 原生渲染已完成。环境和演示共用六自由度逆运动学与三指阻抗，球和手仅通过 MuJoCo 物理接触交互。[G1 移植报告](rounds/R004_report.md)
- 三阶段统一为 48 维观测和 6 维米制残差，R013 的各轴范围为 ±0.12 m，并按相邻控制步的残差差值扣分。Phase 1 屏蔽右臂残差，Phase 2–3 双臂均叠加残差。[接口和加载验证](rounds/R010_report.md)
- Phase 2 的开局球位和线速度各轴分别采样均匀扰动 ±0.02 m 和 ±0.05 m/s。正式评估使用固定种子 100–109，每局最多 500 步。

## 训练与验收

- **Phase 1 PASS。** R010 完成 500,000 步，45 万步最佳检查点十种子掉球率 0%，最长连续达标接回 10 次，平均落点误差 0.0072 m，平均相对峰值 0.377 m。最佳模型和配套归一化文件位于 `results/g1_ppo_r010_phase1_full`。[R010 报告](rounds/R010_report.md)
- **Phase 2 FAIL。** R011 从 Phase 1 最佳模型新增 100 万步。其最佳模型原协议掉球率为 40%，在 R012 随机化面板复验为 60%。[R011 报告](rounds/R011_report.md)
- **R012 已完成另 100 万步追加训练。** 90 万步最佳模型在相同随机化面板上掉球率为 30%，交替接回率 92.0%，连续达标接回 10 次，平均落点误差为 0.0249 m，平均相对峰值为 0.599 m。最终模型掉球率为 50%。两份模型均超出 10% 门槛。
- R012 模型和逐种子对照位于 `results/g1_ppo_r012_phase2_finetune`。[R012 报告](rounds/R012_report.md)


- **R013 已完成另 100 万步追加训练。** 最佳模型来自新增 50,000 步，掉球率 60%、交替接回率 87.3%、最长连续达标接回 9 次、平均落点误差 0.0481 m。最终模型掉球率 70%。同一冻结 R012 策略仅放宽限幅的对照，掉球率从 30% 升至 80%。
- **Phase 2 仍未通关，Phase 3 未训练。** R013 产出位于 `results/g1_ppo_r013_phase2_mastery`。[R013 报告](rounds/R013_report.md)。

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r013_phase2_mastery/best_model.zip --episodes 10
```

[历史实验与验收规范](04_EXPERIMENTS.md) · [共享 G1 运动学](../../src/controllers/g1_kinematics.py)
