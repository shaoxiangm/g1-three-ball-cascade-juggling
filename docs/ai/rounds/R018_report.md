状态为完成，R018 默认展示通过十种子门槛。

# R018 · 实验室喂球起手与电驱展示

- 开始时 HEAD 为 `16e32ec3735d21bf97436a86e9a1df9888e156de`。代码为 `172754732b0ee7d8b73a1627b54bd79918215251`。Windows Python 3.13，正式验证在干净工作树运行，主工作区原有 `docs/resources/` 保留。全轮运行范围为 MuJoCo 物理仿真与渲染检查。
- `feeder` 从双手各持一球、第三球放在左侧托杯开始。喂球器由一根约 74.5° 的滑轨和联动托杯组成，球接触使用无摩擦的 `condim=1` 显式接触对。支架不参与 G1 碰撞，球在离杯被确认后才进入手掌来球预瞄。重置后只写关节执行器命令，球体运动由 MuJoCo 动力学与接触推进。
- `realistic` 在肩、肘使用 0.0257 kg·m² 反射惯量、0.19 N·m·s/rad 阻尼和 0.005 N·m 摩擦损失。腕部为 0.010 kg·m²、0.18 N·m·s/rad 和 0.002 N·m。驱动用原生 8.1 ms 一阶执行器滤波和速度–力矩线性包络，空载速度参数为肩肘 35 rad/s、腕部 45 rad/s。扭矩前馈做离散相位超前并受速度包络限制。开发测试中，腕部统一 ±5 N·m 限幅在第 107 步掉球，正式配置保留各轴额定限幅。
- 保留锁腰、六自由度臂部 IK 及 R016 的外接内抛参考坐标。展示模式重新标定首轮抛接时序，接球缓冲深度 30.15 mm、蓄力下沉深度 42.15 mm。
- 增加红、钴蓝、橙三色和无碰撞赤道环带，保留 `obs_front`，新增 `obs_lab_34`。两机位已检查离屏首帧。Gymnasium 训练入口及已有模型 CLI 默认保持 `steady + ideal`。Phase 3 零残差评估 CLI 和演示默认 `feeder + realistic`。

## 实测结果

[已验证] 三阶段环境冒烟通过，统一接口仍为 48 维观测与 6 维 ±0.05 m 米制残差。

[已验证] 固定双臂的独立喂球器测试中，球在名义接球平面的 XY 误差为 **0.058 mm**，角速度在六位小数精度下为 **0.000000 rad/s**，飞行时间 **0.4063 s**，掌心最大漂移 0.48 mm。联动测试首次左手、右手实际离球分别为 **0.320 s** 和 **0.620 s**。

| 配置 | 跑满 500 步 | 空中碰撞局数 | 掉球局数 | 最长无碰撞级联 |
|---|---:|---:|---:|---:|
| R016 回归 `steady + ideal` | 9/10 | 0/10 | 1/10 | 449 步 |
| R018 展示 `feeder + realistic` | 10/10 | 0/10 | 0/10 | 412 步 |

[已验证] 新配置十局均达到 412 步连续无碰撞级联。两组均使用种子 100–109。旧开局 XY 扰动为 ±0.30 mm。新配置对手掌初始球位采用逐轴 ±0.03 mm 装夹扰动，第三球由固定托杯定位。本比较覆盖展示条件下的重复性，两组开局扰动尺度有别。[旧配置逐种子输出](../../../results/g1_r018_showcase/steady_ideal.md) · [新配置逐种子输出](../../../results/g1_r018_showcase/feeder_realistic.md)

[已验证] R016 种子 109 中，0 号球在 1.316 s 从右掌释放，预测穿过左接球平面时 Y 为 0.324 m，比名义点向外偏 12.9 cm。该误差超过当时预瞄的 10.5 cm 横向修正限幅。左掌在 1.944 s 与球接触，随后球落地并在第 128 步终止。

[已验证] 默认无窗口演示完成 10.000 s，共 29 次离手、28 次实际接回，各球分别接回 9、9、10 次，零掉球、零空中碰撞。依照沿用的固定间隔诊断，有 18 次离手间隔偏差或同侧间隔记录，节拍仍随接触而变化。[演示日志](../../../results/g1_r018_showcase/demo.log)

## 复跑与 OBS

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode steady --motor-profile ideal --baseline zero --episodes 10
& '.\.venv\Scripts\python.exe' -m experiments.check_side_feeder
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --episodes 10
& '.\.venv\Scripts\python.exe' -m experiments.demo_juggling --headless --seconds 10 --verify-cascade
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --camera obs_lab_34 --render --episodes 1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --camera obs_front --render --episodes 1
```
