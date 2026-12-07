状态：完成（Phase 1 最佳检查点正式验收通过）

# R010 · 六维残差接口与 Phase 1 全量训练

- 开始时 HEAD 为 `0a29a4306a2fad096d28dee0771693cf59bc189c`，训练和评估代码为 `d9c5ab7d4f33fe076eb6e0e02cedc963c84addc7`。原工作区的未跟踪资料 `docs/resources/` 保留，训练在同一代码提交的干净工作树执行。
- Windows Python 3.13，CPU，8 个采样进程，种子 42。新建 6 维输出的 PPO，从零均值残差初始化。500,000 个采样步，250 个完整 rollout，每 25,000 步评估一次，日志耗时 711 s。
- 三阶段使用 48 维观测和 6 维米制残差，各轴范围 ±0.05 m。Phase 1 仅将前三维加到左掌先验，右手保持初始安全姿态。Phase 2–3 对左右掌分别叠加残差，解析先验按对侧接球位置计算出手速度，空中多球时选择各掌预计最早接到的来球。

## 迁移验证

[已验证] 三阶段冒烟通过。在 Phase 1 中分别输入右手 +0.05 m 和 −0.05 m，观测、关节控制、目标及奖励逐步一致。Phase 2–3 的两手 IK 目标各等于先验加对应三维残差。45 万步最佳模型和配套 `VecNormalize` 实际载入 Phase 2 和 Phase 3，各完成一步确定性推理。两个后续阶段均未调用学习入口。

## 十种子正式验收

使用种子 100–109，每局 500 控制步窗口，逐局确定性推理。

| 检查点 | 平均相对峰值 | 平均落点误差 | 掉球率 | 单局最长连续达标接回 | 十局达标接回 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 验收阈值 | ≥0.280 m | ≤0.050 m | ≤10% | ≥5 | — | — |
| R009 残差最终，历史验收 | 0.525 m | 0.0091 m | 50% | 7 | 47 | FAIL |
| R010 最佳，450,000 步 | 0.377 m | 0.0072 m | 0% | 10 | 67 | PASS |
| R010 最终，500,000 步 | 0.373 m | 0.0158 m | 30% | 10 | 67 | FAIL |

[已验证] 训练内批量评估在 450,000、475,000、500,000 步达到正式阈值。训练内 500,000 步评估发生在最后一次 PPO 更新前，使用批量推理。表中最终检查点是在最后一次更新后保存，并以逐局推理复验，掉球率为 30%。最佳检查点逐局复验零掉球，达到全部阈值，后续课程加载路径为 `results/g1_ppo_r010_phase1_full/best_model.zip` 和同目录的 `vec_normalize.pkl`。45 万步备份与两份最佳文件逐字节一致。

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 500000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 25000 --output-dir results/g1_ppo_r010_phase1_full
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_r010_phase1_full/best_model.zip --episodes 10
```

训练复跑需使用新目录。本轮独立评估调用相同的 `src.eval.evaluate` 函数。[逐种子对比](../../../results/g1_ppo_r010_phase1_full/comparison.md) · [最佳模型评估](../../../results/g1_ppo_r010_phase1_full/acceptance_best.md) · [最终模型评估](../../../results/g1_ppo_r010_phase1_full/acceptance_final.md)。
