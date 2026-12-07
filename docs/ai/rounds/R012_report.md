状态：完成（训练与复验完成，掉球率门槛未通过）

# R012 · Phase 2 开局随机化鲁棒性微调

- 开始时 HEAD 为 `37d22465da07dd6a6f0146a05288eff763d1d67e`，训练和复验代码为 `3b5ee9803a0dee51f8ccd2a27a20296621093fb0`。使用干净工作树，保留主工作区未跟踪资料 `docs/resources/`。
- Phase 2 每局从名义球心对 XYZ 各轴独立采样均匀位置噪声 ±0.02 m，对三个线速度分量独立采样均匀噪声 ±0.05 m/s。训练与评估使用同一重置机制。动力学步进、策略网络、奖励和超参数沿用 R011。
- 从 `results/g1_ppo_r011_phase2_full/best_model.zip` 及同目录 `vec_normalize.pkl` 续训，来源模型累计 1,450,000 步。右臂探索标准差为 4.686、4.766、4.828 mm，沿用原值。
- Windows Python 3.13、CPU、8 个并行环境、种子 42、每 50,000 步评估，新增 1,000,000 步，500 次完整 rollout，日志耗时 1,505 s。
- [已验证] 三阶段冒烟通过。64 个测试种子的所有六个初始分量分别符合种子驱动的均匀采样，同种子完整观测可以逐项复现。

## 十种子验收

固定评估种子 100–109，每局最多 500 步，确定性逐局推理，使用模型各自配套的归一化统计。本轮门槛为最佳模型掉球率 ≤10%。

| 检查点／重置条件 | 掉球率 | 交替接回率 | 达标交替接回总数 | 最长连续达标接回 | 平均落点误差 | 平均相对峰值 |
|---|---:|---:|---:|---:|---:|---:|
| R011 最佳／原重置，历史数据 | 40% | 88.0% | 64 | 10 | 0.0216 m | 0.489 m |
| R011 最佳／随机重置 | 60% | 86.9% | 53 | 10 | 0.0234 m | 0.484 m |
| R012 最佳／随机重置，新增 900,000 步 | 30% | 92.0% | 81 | 10 | 0.0249 m | 0.599 m |
| R012 最终／随机重置，新增 1,000,000 步 | 50% | 84.2% | 48 | 9 | 0.0234 m | 0.606 m |

[已验证] 最佳模型在同一随机化面板上将掉球率从 60% 降到 30%，7 局完成 500 步，3 个掉球种子为 100、103、108。全部掉球局都已起抛，因此这批逐局结果中的失败发生于起抛后。20 次训练内评估均未达到掉球门槛，90 万步批量评估为 40%，独立逐局复验为 30%。本轮完成预算，Phase 2 未通关，Phase 3 未启动。

## 复跑与产出

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.train --phase 2 --resume-from results/g1_ppo_r011_phase2_full/best_model.zip --vec-normalize-path results/g1_ppo_r011_phase2_full/vec_normalize.pkl --total-timesteps 1000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r012_phase2_finetune
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r012_phase2_finetune/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r012_phase2_finetune/ppo_phase2.zip --episodes 10
```

训练复跑需用新目录。实际复验调用同一 `src.eval.evaluate`。[逐种子对比](../../../results/g1_ppo_r012_phase2_finetune/comparison.md) · [R011 随机基线](../../../results/g1_ppo_r012_phase2_finetune/acceptance_baseline.md) · [最佳模型](../../../results/g1_ppo_r012_phase2_finetune/acceptance_best.md) · [最终模型](../../../results/g1_ppo_r012_phase2_finetune/acceptance_final.md)。
