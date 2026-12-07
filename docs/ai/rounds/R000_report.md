# R000 Report

- 状态：完成
- 关联任务：填充项目文档，搭建 Phase 1 MuJoCo 和 PPO 脚手架。
- 本轮开始时 HEAD / 代码 commit：不可用。项目目录没有 Git 仓库。
- 运行环境：Windows，Python 3.13.9，MuJoCo 3.17.0，Gymnasium 1.4.0，Stable-Baselines3 2.9.2，PyTorch 2.14.1+cu130（训练用 CPU）。验证复用了本机 `mujoco_arm_lab` 的解释器和 MuJoCo，以及另一个现有 Python 环境中的 PyTorch。所缺的依赖安装到临时路径。

## 交付

项目目标、架构、决策、状态和课程路线写入 `docs/ai/`。三个代码入口位于 `src/assets/juggler.xml`、`src/envs/juggling_env.py` 和 `src/train.py`。项目依赖与冒烟检查分别位于 `requirements.txt` 和 `experiments/smoke_phase1.py`。

## 验证结果

| 检查 | 结果 |
|---|---|
| Gymnasium 与 SB3 接口 | 34 维观测、3 维动作、14 个关节电机。掉球触发终止，达到步数上限触发截断。 |
| 单臂预设动作、种子 0 | 通过实际接触抛出并接回一次，球心峰值 1.1554 m，下降穿过接球口平面时横向误差 0.0229 m。末端目标误差低于 0.02 m，右臂最大角度偏差低于 0.01 rad。 |
| 垂直恢复系数抽查 | 固定漏斗底部正中上方 0.05、0.20、0.45 m 静止落球。入射速率分别为 0.981、1.982、2.963 m/s。在 1.5 s 仿真内均未出现分离回弹，按该测量定义有效恢复系数为 0.000。编译后的接触使用 `condim=6`，接触摩擦向量为 `[1.2, 1.2, 0.025, 0.004, 0.004]`。 |
| PPO CPU 短跑 | 种子 0，共 64 个交互步，两个 rollout，保存 `ppo_phase1.zip` 和 `monitor.csv`。 |

## 复跑命令

使用本机 Python 环境，从项目根目录执行。默认输出写入 `results/phase1_ppo/` 下带时间戳的子目录。也可用 `--output-dir` 指定尚未创建的目录。

```powershell
python -m pip install -r requirements.txt
python -m experiments.smoke_phase1
python -m src.train --total-timesteps 64 --n-steps 32 --batch-size 16 --seed 0
```

## 未验证的部分

预设动作只覆盖单一种子和一条动作序列。PPO 短跑检验了训练数据流和检查点写出，学习策略的接球成功率仍待正式训练与评估。固定漏斗测试覆盖垂直撞击漏斗底部，漏斗壁、斜撞击和实物沙球的恢复行为仍待测量。Phase 2 与 Phase 3 尚待实现。
