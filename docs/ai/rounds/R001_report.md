# R001 Report · 完成

- 关联任务：三阶段预训练基建、Git 初始化和短程联调。
- 本轮启动时无 Git 仓库。初始化后将 R000 快照提交为 `3a15ab1a508eb5ce5eeaa46b0ee3a78f92a1e71c`。
- R001 实现提交 `312db3fc1f19eb2661df0ff896969d184fa9c4b2`，最终验证代码 `97c9b6fc0b6fbdb37ac8b2e1ed3cc483e114b298`。正式工程冒烟在该干净工作区执行。
- 本机 Windows Python 3.13.9，复用 MuJoCo 3.17.0，配合 Gymnasium 1.4.0、Stable-Baselines3 2.9.2 和 PyTorch 2.14.1+cu130。训练用 CPU，缺少的依赖沿用 R000 的临时路径。

## 实现

- 三阶段统一观测为 14 关节角、14 关节角速度、3 × 6 球状态，共 46 维。动作始终为双臂各三维目标点。Phase 1 右臂保持初始安全关节姿态，左杯初始球的水平坐标各加入 ±0.02 m 扰动。Phase 1–2 的两颗备用球通过焊接约束固定在工作空间外，在观测中填零。
- Phase 2 根据实际起抛手和稳定接球手奖励对侧接球。Phase 3 从左杯一球和两颗具有不同高度、线速度的初始来球开始，后续轨迹由 MuJoCo 推进。奖励包含球心距惩罚、多球滞空与交替接球时间间隔。同手接回使对应球的级联计时失效，直到该球再次完成对侧接球。
- 按 `04_EXPERIMENTS.md` 汇总固定的 10 个评估种子。连续次数或时长要求由单局达到，平均值按事件汇总。无起抛的零动作基线即使不掉球也无法通过。
- 默认每 10,000 个训练交互步评估一次，在触发步数尚未到达时也会在训练结束评估。最佳检查点按固定种子组平均回报选择，同目录的 `best_model.zip` 和 `vec_normalize.pkl` 成对保存。最终检查点 `ppo_phaseN.zip` 使用 `final_vec_normalize.pkl`。默认结果目录为 `results/phaseN_ppo/<时间戳>/`。

## 已验证

| 检查 | 观测结果 |
|---|---|
| `python -m experiments.smoke_all_phases` | 三阶段均为 46/6 维，重置和步骤输出有限。备用球保持固定，Phase 1 右臂目标锁定。单臂预设抛接峰值 1.1797 m、横向误差 0.0390 m。Phase 2 的构造来球用真实接触验证了同手与对侧的评分差异。Phase 3 验证了球距惩罚和实际空中球间接触检测。 |
| `python -m src.eval --phase 1` | 10 个固定种子每局均运行 500 步，掉球率 0%，无起抛与有效接球，整组 FAIL。 |
| Phase 3 PPO，种子 0，64 步 | 保存了最佳模型及归一化统计。独立 CLI 加载所得结果与训练回调的摘要一致。三球测试的最长合格级联为 0 步，整组 FAIL。 |
| Windows 两进程与跨阶段恢复 | Phase 2 在两个采样子进程累计 32 步。Phase 3 加载 Phase 2 最终模型及统计，再运行 32 步，累计计数为 64。归一化观测样本计数从 34.0001 增至 67.0001。 |
| Git 忽略检查 | 忽略结果目录、最佳模型、归一化统计、日志和临时文件，保留 `results/.gitkeep`。 |

首次工程验证遇到 MuJoCo 命名 body 视图无法访问重力补偿的属性错误。修复后由 MJCF 编译备用球的重力补偿，并在 Phase 3 用模型数组关闭。保留失败记录，复跑的三阶段冒烟、评估及训练均通过。

## 复跑命令

以下在装有 `requirements.txt` 依赖的 Windows Python 3.13 环境运行。显式输出目录须使用新路径。

```powershell
python -m experiments.smoke_all_phases
python -m src.eval --phase 1
python -m src.train --phase 3 --total-timesteps 64 --n-steps 32 --batch-size 16 --seed 0 --output-dir results/r001_smoke/phase3
python -m src.eval --phase 3 --model-path results/r001_smoke/phase3/best_model.zip
python -m src.train --phase 2 --total-timesteps 32 --n-steps 16 --batch-size 16 --n-envs 2 --eval-freq 32 --seed 0 --output-dir results/r001_smoke/phase2_parallel
python -m src.train --phase 3 --resume-from results/r001_smoke/phase2_parallel/ppo_phase2.zip --total-timesteps 32 --n-steps 32 --batch-size 16 --seed 0 --output-dir results/r001_smoke/phase2_to_phase3
```

## 验证边界

- R001 验证涵盖工程路径和受控物理事件。三阶段正式策略训练及达标验收留待后续研究。
- R000 的检查点使用 34 维观测和 3 维动作。跨阶段续训使用 R001 的 46/6 维模型及与之配对的归一化文件。`01_ARCHITECTURE.md` 保留模板规定的 R000 架构记录，R001 生效的接口见 `03_STATE.md` 和本报告。
