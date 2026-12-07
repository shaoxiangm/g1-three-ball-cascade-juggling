状态：完成（训练与复验完成，Phase 2 正式验收未通过）

# R013 · 残差限幅与动作平滑

- 开始时 HEAD 为 `e85dd639568ef4145c6a42d39d1d149356188382`，训练与复验代码为 `5e66c38b1ca37112eb735241b32c00c9fc695e9d`。使用干净工作树，项目中未跟踪的 `docs/resources/` 保留。
- 三阶段均使用 6 维米制动作，每轴硬截断为 ±0.12 m。不乘缩放系数。每控制步从奖励扣除 `0.05 * sum((applied_residual - previous_residual)**2)`，上一动作在每局重置为零。Phase 1 屏蔽的右三轴在计算前置零，避免对无效指令扣分。Phase 2 开局位置和速度随机化沿用 R012。
- [已验证] 三阶段冒烟、物理限幅、恒定动作零平滑扣分、反向动作、回合重置及右手屏蔽通过。SB3 加载时仅迁移旧六维动作空间边界，策略和优化器张量逐项相同，配套观测归一化统计延续。R012 最佳检查点累计 2,350,000 步。
- 新增 1,000,000 步，结束累计 3,350,000 步。Windows Python 3.13、CPU、8 个环境、种子 42、OMP 和 MKL 单线程。500 次 rollout，训练日志耗时 1,022 s。每 50,000 步评估，排序仍为达标接回数、较低掉球率、平均回报。

## 十种子正式验收

种子 100–109，每局窗口 500 步，逐局确定性推理及同模型配对归一化统计。冻结 R012 权重的两行使用同一次限幅对照，只有实际应用的残差上限不同。

| 策略 | 掉球率 | 交替接回率 | 最长达标连续接回 | 平均落点误差 | 平均相对峰值 | 总达标接回 |
|---|---:|---:|---:|---:|---:|---:|
| 验收阈值 | ≤10% | ≥85% | ≥5 | ≤0.050 m | ≥0.280 m | — |
| R012 权重，±5 cm，零新增步 | 30% | 93.2% | 10 | 0.0258 m | 0.599 m | 82 |
| R012 权重，±12 cm，零新增步 | 80% | 84.7% | 9 | 0.0731 m | 0.621 m | 50 |
| R013 最佳，新增 50,000 步 | 60% | 87.3% | 9 | 0.0481 m | 0.614 m | 55 |
| R013 最终，新增 1,000,000 步 | 70% | 82.2% | 7 | 0.0209 m | 0.811 m | 37 |

[已验证] 原策略在掉球局最后 50 步中有 20% 的步至少一轴的未裁剪策略均值超出 5 cm；未掉球局为 8%。冻结权重只放宽限幅时，掉球率由 30% 升至 80%。续训后的最佳模型掉球率为 60%，其他四项达标。训练内最佳评估掉球率为 50%，独立逐局复验为 60%。20 次定期评估无一通过全部阈值。限幅触发与掉球相关，但这组结果未确立限幅是失败原因。Phase 2 未通关，Phase 3 未启动。

## 复跑与产出

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -m src.train --phase 2 --resume-from results/g1_ppo_r012_phase2_finetune/best_model.zip --vec-normalize-path results/g1_ppo_r012_phase2_finetune/vec_normalize.pkl --total-timesteps 1000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r013_phase2_mastery
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r013_phase2_mastery/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r013_phase2_mastery/ppo_phase2.zip --episodes 10
```

训练复跑需使用新目录。独立验收调用 `src.eval.evaluate`。[逐种子对照表](../../../results/g1_ppo_r013_phase2_mastery/comparison.md) · [最佳模型](../../../results/g1_ppo_r013_phase2_mastery/acceptance_best.md) · [最终模型](../../../results/g1_ppo_r013_phase2_mastery/acceptance_final.md)。
