状态：完成（冲刺验证完成，两项目标未同时通过）

# R009 · 阶跃奖励与软限幅

开始时 HEAD 为 `9727c87`，训练与复验代码为 `e5a6dd8372722370c6cd621989f5f447b45b7642`。Windows Python 3.13 项目环境，CPU，8 个并行环境，种子 42，125 次完整 rollout，累计 250,000 步。训练日志耗时 385 s。

## 实现与验证

- 单球下落时将接球手 XY 的硬边界扩大到以预测落点为中心的 ±0.25 m。先以截断前的目标与落点的水平欧氏距离计算 `-max(0, d_xy - 0.10)`，每控制步扣一次，再对目标逐轴截断。
- Phase 1 保留原线性高度奖励。单次在飞球首次达到相对高度 0.28 m 奖励 +3.0。稳定接回达到相同高度的球奖励 +10.0，低抛稳定接回奖励 +0.5。
- [已验证] 三阶段冒烟通过。定向检查覆盖免罚区、欧氏距离扣分、硬盒、阶跃单次触发及两个接回奖励档。

## 十种子冲刺验收

种子 100–109，每局至多 500 步。两个目标为平均相对峰值至少 0.280 m、达标接回至少一次。

| 检查点 | 平均相对峰值 | 达标接回 | 高度目标 | 接回目标 |
|---|---:|---:|---|---|
| R008 最佳（历史复验） | 0.114 m | 0 | FAIL | FAIL |
| R009 最佳（25,000 步） | 0.057 m | 0 | FAIL | FAIL |
| R009 最终（250,000 步） | 0.323 m | 0 | PASS | FAIL |

[已验证] 125,000 步时，首次定期评估的平均相对峰值达到 0.306 m，此后的五次定期评估也超过 0.280 m。所有定期评估的达标连续接回均为零。最终模型有 9 个种子至少达到一次目标高度，稳定接回为零。

最佳保存沿用稳定接回数、较低掉球率、平均回报的排序。25,000 步模型有更多低抛接回，因而保留为最佳。用训练时的批量评估方式重跑该模型，得到 16 次稳定接回、平均相对峰值 0.060 m，与训练评估一致。独立评估逐局推理得到 21 次稳定接回和 0.057 m。两种方式下达标接回均为零，验收结论一致。

## 复跑与产出

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 250000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 25000 --output-dir results/g1_ppo_r009_sprint/phase1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r009_sprint/phase1/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r009_sprint/phase1/ppo_phase1.zip --episodes 10
```

重跑训练需要新输出目录。实际独立复验调用 `src.eval.evaluate`。两个模型使用各自配对的归一化统计。[冲刺对比](../../../results/g1_ppo_r009_sprint/phase1/comparison.md) · [最佳模型十种子表](../../../results/g1_ppo_r009_sprint/phase1/acceptance_best.md) · [最终模型十种子表](../../../results/g1_ppo_r009_sprint/phase1/acceptance_final.md)。Phase 2 和 Phase 3 未启动。
