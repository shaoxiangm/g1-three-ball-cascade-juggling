状态：部分完成

# R005 · G1 PPO Phase 1 正式训练

- 本轮开始时 HEAD / 验证代码：`adbac711d714852197649464f48934352c6fb505`。工作区干净，本轮使用原代码。
- Windows Python 3.13 项目虚拟环境，MuJoCo 3.17.0、Stable-Baselines3 2.9.2、PyTorch 2.15.0+cpu。
- 输出目录：`results/g1_ppo_20261207_162722_083/phase1`。训练种子 42，8 个采样进程，500 个每环境 rollout 步，batch size 80。每 50,000 个采样步评估一次。

## 验收

[已验证] Phase 1 完成 500,000 步训练。重新加载最佳检查点和最终检查点，用种子 100–109 各跑一局，窗口 500 步。

| 检查点 | 平均峰值（≥ 0.65 m） | 平均落点误差（≤ 0.05 m） | 掉球率（≤ 10%） | 最长连续接回（≥ 5） | 判定 |
|---|---:|---:|---:|---:|---|
| 最佳回报 | 1.355 m | 0.451 m | 100% | 0 | FAIL |
| 最终 PPO | 1.357 m | 0.449 m | 100% | 0 | FAIL |

[已验证] 最佳回报策略在十个种子上各抛出一次，均在 44–58 步触地，接回数为零。5 万步时平均落点误差 0.067 m，掉球率 50%，最长连续接回 1 次，平均回报 0.76。50 万步时平均回报为 2.02，三项接球指标同时恶化。逐种子复验表为 `acceptance_best.md` 和 `acceptance_final.md`，训练中的十次评估保存在同目录的 `evaluation_*.md`。

[推断] 高度项在球心超过 0.60 m 后仍随峰值增加。Phase 1 的同手接回即时奖励为零，触地会终止回合。该奖励结构与回报上升、接回表现恶化的现象一致。调整后的效果待验证。

## 待决

按批准的验收门槛暂停课程，Phase 2 和 Phase 3 尚未启动。下一轮可检验封顶高度奖励、增加接回与掉球的信号，以及让最佳检查点优先满足验收指标。调整代码或增加训练预算前需批准。

## 复跑

从项目根目录运行。训练的输出目录需使用新路径。

```powershell
& '.\.venv\Scripts\python.exe' -m src.train --phase 1 --total-timesteps 500000 --n-envs 8 --n-steps 500 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_reproduction/phase1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_20261207_162722_083/phase1/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 1 --model-path results/g1_ppo_20261207_162722_083/phase1/ppo_phase1.zip --episodes 10
```
