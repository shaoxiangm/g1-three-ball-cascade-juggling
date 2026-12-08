完成。L1/L2 回归通过，L3 估计误差改善，受扰动闭环尚未恢复级联。

# R020 · 延迟视觉与球体估计

- 起始提交 `db57c3f`，验证代码 `cafbcc080230ab894230b7614724a2af588c4b3b`。在干净工作树中使用 Windows Python 3.13 的项目环境完成。本轮仅做零残差评估、仿真回放与感知对照。
- Phase 3 新增 `l3_vision_mild` 和 `l3_vision_moderate`。轻度档在 L1 驱动上启用 L3 感知。中度档叠加 R019 的完整 L2 Mild 机电与物理扰动。旧档沿用原路径。
- L3 的接抛预瞄、离手确认、滑移反馈及环境 ball observation 使用延迟视觉链的输出。相机只采样位置。MuJoCo 真值用于生成相机测量、物理仿真与独立评分。掌部和托杯接触作为理想化二值触觉信号。
- `src/control/ball_estimator.py` 在采集时间戳进行卡尔曼更新，再用重力模型推演到当前子步。无帧时继续预测。承托时切到高过程噪声的等速模型，接触切换时增加速度不确定度。关闭时保持最近收到的坐标，用相邻有效帧的拍摄时差计算速度。
- 相机丢失独立作用于每帧的每颗球，关节测量在每个物理子步更新。角度测量以 0.00025 rad 量化。关节测量误差通过雅可比一阶修正进入反馈，L3 中度的控制反馈同时保留 L2 的零偏和背隙。
- 相机和编码器使用 episode RNG 派生的独立随机流。三组 L3 在运行种子 101 后重置至 100，复现相同轨迹。NumPy 全局随机状态检查通过。

| 档位 | 相机帧率 | 帧延迟 | 位置噪声 σ(X/Y; Z) | 丢帧率 | σ(q) | σ(dq) |
|---|---:|---:|---:|---:|---:|---:|
| Mild | 100 Hz | 16 ms | 1.5; 2.5 mm | 2% | 0.0005 rad | 0.015 rad/s |
| Moderate | 60 Hz | 24 ms | 3.0; 5.0 mm | 5% | 0.001 rad | 0.030 rad/s |

[已验证] 相机采集时间对齐到不早于标称采集时刻的首个 2 ms 子步。100 Hz 的首三帧交付于第 8、13、18 子步，60 Hz 为第 12、21、29 子步。回归通过三阶段冒烟。L1、L2 Mild 各十局的积分状态、观测、奖励轨迹和逐种子指标均逐比特匹配 R019。L1 为 10/10 满步、0 掉球、0 碰撞、412 步级联。L2 Mild 为 0/10 满步、10% 掉球、90% 碰撞。

## 十种子闭环结果

| 配置 | 满 500 步 | 掉球率 | 空中碰撞率 | 位置 RMSE | 速度 RMSE | 落点 RMSE | 落点放大倍数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mild，差分估速 | 0/10 | 80% | 20% | 36.170 mm | 0.539 m/s | 65.215 mm | 4.217× |
| Mild，卡尔曼 | 0/10 | 90% | 10% | 5.221 mm | 0.192 m/s | 8.451 mm | 4.158× |
| Moderate，卡尔曼 + L2 Mild | 0/10 | 100% | 0% | 15.926 mm | 0.399 m/s | 13.151 mm | 3.098× |

位置与速度误差按在空中且已有一次有效视觉测量的样本池计算三维欧氏 RMSE。落点以真值位置和速度计算的理想重力接球平面交点为参考，统计下降且真值到达时间不超过 0.35 s 的样本。放大倍数为落点 XY RMSE 除以同一批有效交点样本的当前 XY 定位 RMSE。三组有效交点占比分别为 382/382、371/372、376/378。此落点误差衡量状态估计对预测的影响，与实际手掌接球误差是两个指标。

[已验证] 另将两种轻度观测器喂入相同 L1 轨迹和相同相机噪声与丢帧，排除闭环轨迹改变的影响。位置 RMSE 从 37.539 降至 3.774 mm，速度 RMSE 从 0.521 降至 0.111 m/s，落点 RMSE 从 64.024 降至 8.845 mm，放大倍数从 6.777 降至 4.368。同轨迹状态样本各 9,269，有效交点分别为 4,460/4,460 和 4,454/4,460。

闭环中滤波减少一局碰撞，增加一局掉球，终止步数中位数由 60.5 增至 64.5。各 L3 组连续无碰撞级联均为 0 步。中度同时改变感知强度和执行端扰动，其结果代表组合影响。[逐种子评估](../../../results/g1_r020_sim2real_l3/report.md) · [结构化结果](../../../results/g1_r020_sim2real_l3/results.json)

## 复跑

```powershell
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m experiments.check_vision
& '.\.venv\Scripts\python.exe' -m experiments.demo_juggling --realism-level l3_vision_mild --no-use-estimator --camera obs_lab_34 --headless --seconds 1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l3_vision_mild --no-use-estimator --camera obs_lab_34 --render --episodes 3
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l3_vision_mild --use-estimator --camera obs_lab_34 --render --episodes 3
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l3_vision_moderate --use-estimator --camera obs_lab_34 --render --episodes 3
```
