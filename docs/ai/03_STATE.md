# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R002
- R001 基线：`844368e`
- R002 验证代码：`1ff717b`

## 完成情况

- **仿人双臂与模型控制三球演示 · Completed**。新版场景包含黑色 T 型支架、两条白色七自由度臂、橙白及蓝黑五指手、彩色沙球、蓝色天空和带阴影的蓝白棋盘地面。
- 控制器以重力抛物线预瞄确定接球点，按接球、蓄力、抛球、复位切换。接触触发柔性抓持约束，近落点时手掌下沉，双臂通过阻尼最小二乘 IK 和关节扭矩跟踪轨迹。
- [已验证] 原生窗口原速运行 5 秒，三球保持在场，完成 15 次有效接回。13 次完整飞行均为 0.680 s。无界面复核 30 秒完成 88 次接回，两次测试均未掉球或发生空中球间碰撞。
- R001 的 PPO 课程继续使用原模型 `src/assets/juggler_curriculum.xml`，三阶段接口仍为 46 维观测、6 维动作。R002 仿人手控制演示使用 `src/assets/juggler.xml`。R001 课程回归通过，正式策略训练待开展。

## 关键文件

| 文件 | 作用 |
|---|---|
| [juggler.xml](../../src/assets/juggler.xml) | 仿人双臂、五指手和渲染场景 |
| [cascade_controller.py](../../src/controllers/cascade_controller.py) | 抛物线预测、四相位状态机和逆运动学 |
| [demo_juggling.py](../../experiments/demo_juggling.py) | MuJoCo 实时查看器和运行指标 |
| [R002_report.md](rounds/R002_report.md) | 验证条件、结果和实现取舍 |

## 复跑

在项目根目录用装有 `requirements.txt` 依赖的 Windows Python 3.13 运行。

```powershell
python -m experiments.demo_juggling
python -m experiments.demo_juggling --seconds 5 --verify-cascade
python -m experiments.demo_juggling --headless --seconds 30 --verify-cascade
```

`P` 暂停或继续，`R` 恢复初始级联状态。
