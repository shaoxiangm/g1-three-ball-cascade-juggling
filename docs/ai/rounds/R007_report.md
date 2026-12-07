状态：完成（短跑与复验完成，Phase 1 未达标）

# R007 · 相对高度奖励与防持球短跑

本轮开始时 HEAD 为 `42b1fce`，训练和验证代码为 `ae416d05727d578b60db3ee34fac05737e719de9`。使用 Windows Python 3.13 项目环境和 CPU，训练了 200,000 步，8 个并行环境，训练种子 42，100 次完整 rollout。训练日志耗时 303 s。

## 公式与验证

- 以世界坐标 0.922 m 为基准。相对高度奖励按峰值增量线性累计，在 0.42 m 封顶为 +1.5。飞行超过 0.55 m 的部分按 -2.0 倍计罚。下落预瞄计算球穿过世界坐标 0.92 m 平面时的预测水平落点，使用指定的指数奖励。
- 按控制步累计持球计数，超过 25 步后每个接触步扣 0.03。无接触时暂停累计，只有自由飞行达到相对高度 0.25 m 才清零。离手时竖直速度严格大于 1.2 m/s 触发 +0.5，直到合格接回结束周期前最多支付一次，微抛接回不能重开起抛奖励。稳定接回达到相对高度 0.25 m 的球奖励 +4.0。
- 球心低于世界坐标 0.72 m 或触地时终止，扣 3.0。飞行密集奖励按控制步对 MuJoCo 子步取平均。Phase 1 仅使用本轮指定的六类奖励。
- 验收平均峰值与连续接回使用相对高度 0.28 m，精确世界坐标为 1.202 m。接回奖励的触发线仍为相对高度 0.25 m。
- [已验证] 定向检查覆盖三阶段接口、持球扣分边界、起抛奖励、有效飞行清零、峰值封顶、超高惩罚、落点预瞄、接回、掉球和通过阈值。

## 十种子复验

| 检查点 | 起抛总数 | 接回总数 | 达相对 0.28 m 的种子 | 平均相对峰值 | 平均落点误差 | 掉球率 | 最长连续接回 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 最佳（175,000 步） | 10 | 0 | 0/10 | 0.249 m | 0.422 m | 60% | 0 | FAIL |
| 最终（200,000 步） | 10 | 0 | 3/10 | 0.263 m | 0.461 m | 80% | 0 | FAIL |

[已验证] 两个检查点各在全部 10 个种子上起抛一次。最佳与最终分别有 4 局和 7 局达到 0.25 m 的有效飞行线。八次训练内评估均无接回。最佳由 60% 掉球率和该掉球率下较高的平均回报选出。R006 的两个检查点在各自原复验中均为零起抛。本轮改变了奖励和验收高度，结果没有隔离各项奖励的独立影响。

## 复跑与产出

```powershell
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 200000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 25000 --output-dir results/g1_ppo_r007_sprint/phase1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r007_sprint/phase1/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r007_sprint/phase1/ppo_phase1.zip --episodes 10
```

重跑训练需要新目录。实际复验通过 `src.eval.evaluate` 使用同一固定种子、确定性推理及配对归一化统计。[对比表](../../../results/g1_ppo_r007_sprint/phase1/comparison.md) · [最佳模型十种子表](../../../results/g1_ppo_r007_sprint/phase1/acceptance_best.md) · [最终模型十种子表](../../../results/g1_ppo_r007_sprint/phase1/acceptance_final.md)。Phase 2 和 Phase 3 未启动。
