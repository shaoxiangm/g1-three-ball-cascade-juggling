# 03 当前状态

- 最后更新：2026-12-07（Asia/Singapore）
- 当前轮次：R004
- R003 基线：`66aee9d`
- R004 验证代码：`96040a8`

## 完成情况

- 工业外观和暗调场景已接入。xArm7 网格来自 MuJoCo Menagerie，左右 Ability Hand 网格来自 PSYONIC 官方仓库。40 个网格实例关闭碰撞，手部使用透明原始几何体承托球，演示模型等式约束数为 0。
- 初始逆运动学和运行控制使用左右镜像的肘部姿态偏置。左、右肘向外位置均值较 R003 分别增加 4.3 cm、3.3 cm。肘部在部分相位仍处于肩线内侧。
- [已验证] 15 秒无界面及原速窗口均接回 48 次，无掉球、无空中球间碰撞。46 次完整飞行有 45 次峰值在离手掌心上方 0.38–0.45 m，整体均值 0.412 m，最大值 0.550 m。
- R001 课程回归通过。

## 复跑

```powershell
python scripts/fetch_menagerie_assets.py
python -m experiments.demo_juggling
python -m experiments.demo_juggling --headless --seconds 15 --verify-cascade
python -m experiments.demo_juggling --seconds 15 --verify-cascade
```

[资产来源与许可](../../src/assets/menagerie/README.md) · [R004 报告](rounds/R004_report.md)
