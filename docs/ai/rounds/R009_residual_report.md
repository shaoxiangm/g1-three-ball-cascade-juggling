状态：完成（已验证高抛并接回，Phase 1 正式验收未通过）

# R009 · 解析先验与残差 PPO

开始时 HEAD 为 `51e53c7`。源码验证提交为 `60d0226e5481cebd4e880d86af3aa1d25b62fd57`。原 R009 阶跃奖励输出与报告保留，本轮输出使用 `results/g1_ppo_r009_residual_sprint`。主工作区含未跟踪资料 `docs/resources/`，验证在同一代码提交的干净工作树运行。

## 实现

- 解析先验从球心位置和速度预测下降交点，并以低于静置掌心 0.022 m 的平面迎球。左掌连续承托 0.055 s 后进入椭圆蓄力、五次多项式抛球和复位轨迹。弹道释放速度根据 0.43 m 目标相对峰值求解。控制只向 G1 关节和手指执行器发指令，球在回合内由 MuJoCo 接触和重力推进。参考掌心目标加 PPO 输出的三轴米制残差，范围各为 ±0.05 m。
- Phase 1 奖励只含三项。达标飞行下降后首次触及左手给 +10，低于 0.72 m 或触地终止扣 5，每控制步扣 `0.1 * ||a||²`。触碰奖励与验收的稳定承托分别计数。Phase 1 观察/动作维度为 48/3，Phase 2–3 为 48/6。旧的六维 Phase 1 模型不能直接加载，也不能直接从新 Phase 1 检查点续训后两阶段。
- PPO 从零均值残差初始化，探索标准差 0.005 m，学习率 3e-5。最佳回调的 Phase 1 选择顺序为达标稳定接回数、较低掉球率、平均回报。设计参考 [Ploeger 与 Peters 的解析先验和任务误差残差学习](https://arxiv.org/abs/2606.16978)。本项目以 PPO 学习笛卡尔位置残差。
- [已验证] 三阶段冒烟、物理接抛、无等式抓持、残差叠加、一次性触碰奖励、−5 终止扣分通过。正式短跑仅一次，使用 Windows Python 3.13、CPU、8 个采样进程、训练种子 42，累计 200,000 步，日志耗时 274 s。

## 十种子复验

固定种子 100–109，每局最多 500 步。表内为逐局确定性复验。

| 策略 | 达标触碰 | 达标稳定接回 | 平均相对峰值 | 平均落点误差 | 掉球率 | 最长连续达标接回 | 正式验收 |
|---|---:|---:|---:|---:|---:|---:|---|
| 零残差解析先验 | 24 | 19 | 0.506 m | 0.0008 m | 100% | 4 | FAIL |
| 最佳检查点 | 40 | 33 | 0.518 m | 0.0131 m | 60% | 6 | FAIL |
| 最终检查点 | 53 | 47 | 0.525 m | 0.0091 m | 50% | 7 | FAIL |

[已验证] 最终策略相对零残差基线多完成 28 次达标稳定接回，掉球率下降 50 个百分点。正式 Phase 1 掉球率要求 ≤10%，其余三项指标均已达到。短跑仅包含一个训练种子，结论限于本次评估面板。

批量定期评估在 200,000 步采样后、最终 PPO 更新前保存最佳检查点。该模型的批量统计为 37 次达标稳定接回和 80% 掉球率，逐局复验为 33 次和 60%。动画采用相同的批量推理，展示种子 109 完成 500 步、连续 7 次达标接回且无掉球的回合。最终模型使用最后一次 PPO 更新后的权重，在逐局复验的接回数和掉球率上表现更好。

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 200000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 25000 --output-dir results/g1_ppo_r009_residual_sprint/phase1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r009_residual_sprint/phase1/ppo_phase1.zip --episodes 10
```

训练复跑需使用新目录。[十种子对比](../../../results/g1_ppo_r009_residual_sprint/phase1/comparison.md) · [零残差](../../../results/g1_ppo_r009_residual_sprint/prior_baseline.md) · [最佳模型](../../../results/g1_ppo_r009_residual_sprint/phase1/acceptance_best.md) · [最终模型](../../../results/g1_ppo_r009_residual_sprint/phase1/acceptance_final.md)。Phase 2 和 Phase 3 未训练。
