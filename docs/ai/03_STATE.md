# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R000
- 本轮开始时 HEAD / 代码 commit：项目目录尚未初始化 Git。

## 已完成

- 已填充项目目标、系统架构、接触决策和三阶段课程路线。
- Phase 1 模型包含两条固定基座的七自由度机械臂、刚性漏斗和一个自由球。策略控制左臂的三维目标，右臂维持初始关节姿态。
- [已验证] 本机 MuJoCo 与 SB3 接口通过冒烟检查。种子 0 的预设动作完成一次仿真抛接，球心峰值 1.1554 m，横向落点误差 0.0229 m。三组固定漏斗垂直撞击无分离回弹。PPO CPU 短跑完成 64 步并生成检查点。

## 进行中

- **Phase 1: Environment & Single-Ball Scaffolding** · **In Progress**
- 后续训练需用独立评估种子测量学习策略的落点误差、接球保持、峰值高度和掉球率。

## 阻塞 / 待决

- 正式课程验收的种子组、评估窗口和成功阈值待登记。

## 关键文件

| 文件 | 作用 |
|---|---|
| [juggler.xml](../../src/assets/juggler.xml) | 双臂、漏斗、单球和接触设置 |
| [juggling_env.py](../../src/envs/juggling_env.py) | 环境、逆运动学、奖励和抛接统计 |
| [train.py](../../src/train.py) | PPO 训练入口 |
| [R000_report.md](rounds/R000_report.md) | 验证命令、结果及适用范围 |

## 复跑

在项目根目录使用装有 `requirements.txt` 依赖的 Windows Python 3.13 环境。

```powershell
python -m experiments.smoke_phase1
python -m src.train --total-timesteps 64 --n-steps 32 --batch-size 16 --seed 0
```
