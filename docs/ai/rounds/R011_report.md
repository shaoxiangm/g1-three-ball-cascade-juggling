状态：完成（Phase 2 训练与复验完成，正式验收未通过）

# R011 · Phase 2 双手交替抛接单球

- 开始时 HEAD 为 `ba942621415cc415999353d3766c033ed56502d0`，训练与复验源码为 `d0844db5bdbe9eee948037372ea74558cc7c21e9`。使用干净工作树，保留主工作区未跟踪的 `docs/resources/`。
- 从 R010 Phase 1 的 450,000 步 `best_model.zip` 和同目录的 `vec_normalize.pkl` 续训。Phase 2 仅新增 1,000,000 步，模型累计 1,450,000 步，500 次 rollout。Windows Python 3.13、CPU、8 个环境、种子 42，OMP 与 MKL 各限制为 1 线程。训练日志耗时 985 s。
- 确认 6 维米制残差按 ±0.05 m 叠加到两侧掌心先验。加载时右臂标准差为 5.034、5.191、4.900 mm，均高于 3 mm，无需重置。定向测试验证：低于 3 mm 的右臂轴恢复为 5 mm，左侧和合格右侧轴保持原值。
- 跨手先验预检发现球会飞过对侧掌心。通过开发种子 0–5 校准跨手蓄力与释放的位置、节拍和横向释放速度。校准设定的零残差先验在该开发面板 19 次起抛中完成 13 次跨手接回。按达标相对高度的对侧稳定接回数、较低掉球率、平均回报保存最佳检查点。
- [已验证] 三阶段冒烟、双臂残差叠加、450,000 步来源、低探索轴的条件重置、连续达标接回计数和正式阈值边界全部通过。

## 十种子正式验收

种子 100–109，逐局确定性推理，窗口 500 步。交替接回率为对侧稳定接回数除以起抛数。达标交替稳定接回还要求该抛相对峰值达到 0.28 m。

| 检查点 | 交替接回率 | 掉球率 | 最长达标连续接回 | 平均落点误差 | 平均相对峰值 | 达标交替接回总数 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 验收阈值 | ≥85% | ≤10% | ≥5 | ≤0.050 m | ≥0.280 m | — | — |
| 续训前 Phase 1 模型在 Phase 2 回放 | 0.0% | 100% | 0 | 0.1916 m | 0.059 m | 0 | FAIL |
| Phase 2 最佳 | 88.0%（66/75） | 40% | 10 | 0.0216 m | 0.489 m | 64 | FAIL |
| Phase 2 最终 | 89.0%（81/91） | 40% | 10 | 0.0188 m | 0.503 m | 81 | FAIL |

[已验证] 两份模型均通过交替接回率、连续接回、落点误差和相对峰值四项，四局掉球导致整体未通过。最佳文件在最后一次 PPO 更新前按批量评估选出，正式逐局复验有 64 次达标接回。最终检查点经更新后保存，正式逐局复验有 81 次。二十次定期评估均未通过全部阈值。Phase 3 保持暂停，等待用户确认。

## 复跑与产出

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -m src.train --phase 2 --resume-from results/g1_ppo_r010_phase1_full/best_model.zip --vec-normalize-path results/g1_ppo_r010_phase1_full/vec_normalize.pkl --total-timesteps 1000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r011_phase2_full
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r011_phase2_full/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 2 --model-path results/g1_ppo_r011_phase2_full/ppo_phase2.zip --episodes 10
```

复跑训练需使用新输出目录。正式复验调用 `src.eval.evaluate`，两份模型分别使用配套归一化文件。[逐种子对比](../../../results/g1_ppo_r011_phase2_full/comparison.md) · [最佳模型评估](../../../results/g1_ppo_r011_phase2_full/acceptance_best.md) · [最终模型评估](../../../results/g1_ppo_r011_phase2_full/acceptance_final.md)。
