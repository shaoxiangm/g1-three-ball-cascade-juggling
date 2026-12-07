# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R003
- R002 基线：`198c6c7`
- R003 验证代码：`aff565b`

## 完成情况

- **纯接触仿人三球级联 · Completed**。R003 演示模型的等式约束数为 0，三个球在初始化后由 MuJoCo 的碰撞接触和重力推进。双臂采用带转子惯量、阻尼、驱动滞后与力矩上限的准直驱模型。
- 手掌联合跟踪笛卡尔位置和姿态，迎球时微倾下沉，沿椭圆舀水弧过渡到抛球，并加入甩腕角速度前馈。五指按迎球、低刚度缓冲后轻拢、离手舒展三个阶段调节阻抗。
- [已验证] 15 秒无界面与原速窗口测试各接回 44 次。60 秒无界面复核接回 176 次。三次均未掉球、未发生空中球间碰撞，抛球节拍偏差计数为 0。
- [已验证] R001 三阶段课程回归通过。R003 使用固定的三球预置开场，课程策略的正式强化学习验收仍待执行。

## 复跑

```powershell
python -m experiments.demo_juggling
python -m experiments.demo_juggling --headless --seconds 15 --verify-cascade
python -m experiments.demo_juggling --seconds 15 --verify-cascade
python -m experiments.demo_juggling --headless --seconds 60 --verify-cascade
```

使用项目依赖齐备的 Windows Python 3.13 环境。`P` 暂停或继续，`R` 恢复开场。

[仿人模型](../../src/assets/juggler.xml) · [级联控制器](../../src/controllers/cascade_controller.py) · [R003 报告](rounds/R003_report.md)
