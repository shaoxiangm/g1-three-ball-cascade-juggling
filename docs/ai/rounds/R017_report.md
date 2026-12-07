状态为完成，Phase 3 强化学习正式验收未通过。

# R017 · Phase 3 三球级联训练

- 开始时 HEAD 为 `73a541b07fcc6fdd7c44594873ad831bb834bb62`。训练和复验使用干净工作树的 `e6b82e71980fd31c4d556e8eec22de4614951e2d`。主工作区保留原有未跟踪资料 `docs/resources/`。
- 从 R014 新增 750,000 步最佳模型及配套 `vec_normalize.pkl` 迁移。训练从累计 3,100,000 步开始，在 6,100,000 步结束。Windows Python 3.13，CPU，8 个并行环境，`n_steps=250`，`batch_size=80`，种子 42，OMP/MKL 各 1 线程。1,500 个 rollout，训练日志耗时 3,970 s。
- 环境沿用 R016 的 48 维观测、6 维残差和逐轴 ±0.05 m 硬限幅，Phase 3 开局 XY 扰动为 ±0.3 mm。相邻动作平滑扣分为零。每新增 50,000 步评估一次，共 60 次。保存顺序优先为本轮正式门槛、跑满局数、较低掉球率和碰撞率，再比较级联步数、达标接回和平均回报。
- 首次启动因外层预建输出目录与训练脚本的目录创建冲突，在采样前退出。修复后由训练入口创建正式目录，完整执行 3,000,000 步。首次启动日志另存于 `results/g1_ppo_r017_phase3_final_startup_error`。

## 十种子正式验收

[已验证] 以冻结观测归一化做确定性推理，每局最多 500 步。门槛为掉球 0/10、跑满 10/10、空中碰撞最多 1/10。R017 最佳检查点来自新增 1,600,000 步。最终检查点的数据来自训练结束时的固定种子评估。

| 对照 | 跑满 500 步 | 掉球 | 空中碰撞 | 最长无碰撞级联 |
|---|---:|---:|---:|---:|
| R016 零残差 | 9/10 | 1/10 | 0/10 | 449 |
| R017 最佳，独立复验 | 0/10 | 8/10 | 2/10 | 0 |
| R017 最终，训练内评估 | 0/10 | 10/10 | 0/10 | 0 |

| 种子 | 步数 | 掉球 | 空中碰撞 | 对侧稳定接回 |
|---:|---:|:---:|:---:|---:|
| 100 | 79 | 是 | 否 | 2 |
| 101 | 79 | 是 | 否 | 2 |
| 102 | 79 | 是 | 否 | 2 |
| 103 | 79 | 是 | 否 | 2 |
| 104 | 79 | 是 | 否 | 3 |
| 105 | 58 | 否 | 是 | 2 |
| 106 | 79 | 是 | 否 | 2 |
| 107 | 79 | 是 | 否 | 3 |
| 108 | 61 | 否 | 是 | 2 |
| 109 | 78 | 是 | 否 | 2 |

[已验证] 最佳模型复验与训练内选择记录一致，三个门槛均未通过。空中碰撞局按 R016 规则即时终止，并单独计入碰撞列。[独立评估原表](../../../results/g1_ppo_r017_phase3_final/acceptance_best.md) · [R016 零残差对照](R016_report.md)

## 复跑与录屏

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -m src.train --phase 3 --resume-from results/g1_ppo_r014_phase2_final/best_model.zip --vec-normalize-path results/g1_ppo_r014_phase2_final/vec_normalize.pkl --total-timesteps 3000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r017_phase3_repro
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r017_phase3_final/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --baseline zero --render --episodes 3
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r017_phase3_final/best_model.zip --render --episodes 3
```

两条回放命令均使用 `obs_front` 和种子 100、101、102。R017 的三个回合会在掉球时提前结束。
