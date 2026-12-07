状态：完成（Phase 2 最佳检查点正式验收通过）

# R014 · 恢复 R012 物理设置与 Phase 2 长线续训

- 开始时 HEAD 为 `1fc3f39c17ebd9271a66a2824068c4de1fcd1b70`，训练与评估代码为 `3d59bc83628dcb95f4a1a3ea3d8204d9c7104b27`。使用干净工作树，保留主工作区未跟踪的 `docs/resources/`。
- `src` 和 `experiments` 与 R012 的 `3b5ee98` 逐文件一致。三阶段六维残差恢复为 ±0.05 m，移除 R013 的相邻动作平滑惩罚和宽限幅加载分支。Phase 2 球位和速度随机化继续为各轴 ±0.02 m 和 ±0.05 m/s。
- [已验证] 三阶段冒烟、真实接触、正式阈值、初始噪声采样、实际左右掌限幅和 R012 权重与归一化文件加载通过。
- 从 R012 最佳模型及其配套 `vec_normalize.pkl` 续训。起始累计 2,350,000 步，追加 2,000,000 步，结束累计 4,350,000 步。Windows Python 3.13、CPU、8 环境、种子 42，OMP 与 MKL 各 1 线程，1,000 次 rollout。日志耗时 1,938 s。

## 十种子正式验收

种子 100–109，每局最多 500 步。使用冻结的配套统计逐局确定性推理。

| 模型 | 掉球率 | 交替接回率 | 最长连续达标接回 | 平均落点误差 | 平均相对峰值 | 总达标接回 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| 正式阈值 | ≤10% | ≥85% | ≥5 | ≤0.050 m | ≥0.280 m | — | — |
| R012 最佳，历史同协议 | 30% | 92.0% | 10 | 0.0249 m | 0.599 m | 81 | FAIL |
| R014 最佳，追加 750,000 步 | 0% | 89.8%（88/98） | 9 | 0.0217 m | 0.651 m | 88 | PASS |
| R014 最终，追加 2,000,000 步 | 70% | 82.4%（42/51） | 9 | 0.0526 m | 0.783 m | 42 | FAIL |

[已验证] 最佳模型十局都跑满 500 步，五项均达标。40 次训练内批量评估中，新增 75 万及 80 万步时通过全部阈值。75 万步时的备份和训练结束保留的 `best_model.zip`、`vec_normalize.pkl` 逐字节一致。该检查点批量评估掉球率为 10%，逐局正式复验为 0%。最终模型掉球率为 70%，表明后段训练没有维持最佳表现。课程转入下一阶段时使用通过的最佳检查点及其配套统计。Phase 3 尚未启动。

## 复跑与产出

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -m src.train --phase 2 --resume-from results/g1_ppo_r012_phase2_finetune/best_model.zip --vec-normalize-path results/g1_ppo_r012_phase2_finetune/vec_normalize.pkl --total-timesteps 2000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r014_phase2_final
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r014_phase2_final/best_model.zip --episodes 10
```

训练复跑需使用新目录。独立复验调用同一 `src.eval.evaluate` 入口。[逐种子对照表](../../../results/g1_ppo_r014_phase2_final/comparison.md) · [最佳模型](../../../results/g1_ppo_r014_phase2_final/acceptance_best.md) · [最终模型](../../../results/g1_ppo_r014_phase2_final/acceptance_final.md)。
