状态：完成（工程验证和短跑完成，Phase 1 未达标）

# R008 · 落点观测与动作限幅

- 开始时 HEAD 为 `65f0216ea58108c5d9632685922290f80c54478b`，训练代码为 `bede3c181d1548225ea301319d6a0a52c2edc05d`。
- 使用 Windows Python 3.13、CPU 和 8 个并行环境，从头训练 200,000 步。训练种子 42，100 次完整 rollout，日志耗时 292 s。
- 三阶段使用 48 维观测及 6 维动作。原 46 个观测分量后追加两个世界坐标分量。使用已有抛物线解和模型重力 9.81 m/s²，求球在下降段与 z = 0.922 m 平面的未来交点。三球阶段取预计最早到达的在飞球；没有可用预测时填零。旧的 46 维权重与归一化统计不能直接加载到 R008 环境。
- 单球正下落且存在预测落点时，仅对接球手的命令 XY 各轴应用 ±0.15 m 限幅，越界每控制步只扣 0.1。Phase 1 使用左手，Phase 2 交接时使用对侧手，滑落时使用原持球手；目标 Z 和三球动作保持原有映射。限幅约束的是命令目标，实际手掌位置仍受逆运动学和机器人可达范围限制。
- [已验证] 三阶段冒烟通过，含真实接球、备用球停放、交接评分和空中碰撞检查。定向测试确认解析落点、两阶段接球手限幅、上升阶段豁免及一次越界恰好扣 0.1。

## 十种子复验

种子 100–109，每局最多 500 步。稳定接回计数包含低抛接回。正式接回要求相对峰值达到 0.280 m。

| 检查点 | 起抛 | 稳定接回 | 达标接回 | 平均相对峰值 | 平均落点误差 | 掉球率 | 验收 |
|---|---:|---:|---:|---:|---:|---:|---|
| R007 最佳，历史复验 | 10 | 0 | 0 | 0.249 m | 0.422 m | 60% | FAIL |
| R008 最佳，25,000 步 | 13 | 10 | 0 | 0.114 m | 0.031 m | 30% | FAIL |
| R008 最终，200,000 步 | 21 | 11 | 0 | 0.132 m | 0.031 m | 100% | FAIL |

[已验证] 同一评估种子组上，R008 最佳策略满足 0.05 m 落点误差标准。相对峰值、掉球率和连续接回三项均未通过。R007 最佳掉球率为 60%，其最终模型为 80%。两轮各自使用对应的环境接口，本轮同时改变了观测和动作，未测量二者的独立贡献。

最佳模型来自训练中定期评估，选择顺序为平均接回数、较低掉球率、平均回报。200,000 步的定期评估发生在最后一次 PPO 权重更新前。最终保存的模型经更新后重新评估，其结果单独记录。Phase 2 和 Phase 3 未训练。

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 200000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 25000 --output-dir results/g1_ppo_r008_sprint/phase1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r008_sprint/phase1/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r008_sprint/phase1/ppo_phase1.zip --episodes 10
```

训练复跑需使用新输出目录。实际复验调用 `src.eval.evaluate`，使用确定性推理和各自配对的归一化统计。[对比表](../../../results/g1_ppo_r008_sprint/phase1/comparison.md) · [最佳模型十种子表](../../../results/g1_ppo_r008_sprint/phase1/acceptance_best.md) · [最终模型十种子表](../../../results/g1_ppo_r008_sprint/phase1/acceptance_final.md)。
