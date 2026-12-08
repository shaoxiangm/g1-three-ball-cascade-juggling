部分完成。无掌内滑移反馈的 L1 通过硬门槛，L2/L3 接抛恢复目标未全部达到。

# R023 · 无滑移抛球、姿态松弛接球与跨拍校准

- 起始提交 `1837686`，消融代码 `883a16a`，锁定 L1 前馈的门槛复验代码 `5ca6c06`，最终复验代码 `9f94f5a`。使用 Windows Python 3.13 与 MuJoCo 3.17.0。固定正式种子 100–109，零残差，每局最多 500 控制步。噪声、延迟、丢帧及物理漂移沿用 R019/R020 原配置。全轮未启动 RL。

## R022 单变量消融

三组均从 R022 hardened 的 L1 运行，种子固定 100–102。A 仅关闭掌内滑移反馈。B 保留滑移，仅将预测余量和平滑带改为 210/260 mrad。落点为 2 ms 位置样本在下降穿过名义接球平面的线性插值，误差为 XY 欧氏距离。物理真值只用于此诊断。

| 条件 | 0 号球平均偏差 | 1 号球平均偏差 | 回合时长 |
|---|---:|---:|---:|
| R022 L1 | 56.53 mm | 46.50 mm | 10.000 s |
| A 关闭滑移 | 97.24 mm | 82.70 mm | 1.964 s |
| B 早介入限位 | 56.53 mm | 46.50 mm | 1.530 s |

[已验证] 在这三局首轮，关闭滑移分别使两球误差增加 **40.71 mm、36.20 mm**。210/260 mrad 的独立改动在首轮造成的变化小于 0.001 mm，回合约在 1.53 s 结束。该实验拆出的是 L1 的单变量效应。R022 L3 的 112–126 mm 另涉及受扰动出射和接球目标饱和，不能把两个数字直接分摊为那组误差的全部成因。[逐种子消融](../../../results/g1_r023_arch_recovery/ablation.json)

## 无滑移 L1 门槛

[已验证] 前馈按左右首抛和接回再抛分别标定，包含释放速度、首轮纵深和右掌起抛微倾。开发种子 30–39 上，冻结候选 10/10 满步，首轮最大落点误差 17.10 mm，最小球心距 120.70 mm。正式种子只用于锁定后的复验。

[已验证] 最终 hardened 的首轮最大误差 **17.21 mm**，首 1.5 秒最小球心距 **120.34 mm**，10/10 满步、零掉球、零碰撞。L1 legacy 十条轨迹逐比特匹配 R018。三阶段冒烟通过，独立 10 秒无窗口演示接回 28 次。[L1 硬门槛逐局结果](../../../results/g1_r023_arch_recovery/l1_final_gate.json)

## 带扰动控制

- 取消所有 hardened 档的掌内滑移反馈。L1/L2 从非接触的理想位置观测用相邻帧差分估速，承托时暂停取样。L3 延续 R020 延迟视觉和卡尔曼估计。L3 的释放去抖和速度先验来自离手前的带噪掌速与触觉。
- L2/L3 接球预瞄恢复至每轴 ±90 mm，大伸展时降低腕部滚转与偏航任务权重，掌心 XYZ 保持原权重。受扰动档预测余量及平滑带为 75/95 mrad。L1 保留已通过硬门槛的 185/230 mrad 限位参数。
- 左右手各保存二维释放速度补偿，每局清零。手抛球离手至少 160 ms 后，每个合格飞行最多更新一次。触球、异常物体碰撞、落点协方差过大或异常预测会跳过。L2 用自由飞行位置差分，L3 用卡尔曼位置和速度。增益约 0.46–0.47，单次每轴限 ±0.045 m/s，累计限 ±0.12 m/s。L3 Moderate 沿用 R020 原档，即 L2 Mild 与 60 Hz、24 ms 视觉档叠加。

## 十种子正式验收

| 档位 | 跑满 | 掉球 | 碰撞 | 最长 / 平均无碰撞级联 | 关节越限局数 | 腕力峰值 / 饱和次数 | 补偿更新 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 hardened | 10/10 | 0/10 | 0/10 | 410 / 409.8 | 0/10 | 62.9% / 0 | 0 |
| L2 Mild | 0/10 | 8/10 | 2/10 | 0 / 0.0 | 0/10 | 97.3% / 0 | 2 |
| L2 Moderate | 0/10 | 10/10 | 0/10 | 0 / 0.0 | 1/10 | 95.1% / 0 | 0 |
| L3 Mild + 卡尔曼 | 0/10 | 9/10 | 1/10 | 0 / 0.0 | 1/10 | 92.8% / 0 | 23 |
| L3 Moderate + 卡尔曼 | 0/10 | 7/10 | 3/10 | 0 / 0.0 | 3/10 | 91.7% / 0 | 10 |

[已验证] 两个轻度档均为 0/10 满步，最长无碰撞级联 0 步。L2 Mild 无实际越限，L3 Mild 有 1/10 局实际越限，最小关节余量 −0.01598 rad。四档均无腕力额定饱和。开发集也未达到带扰动满局目标。正式回放中，L2 Mild 仅触发 2 次补偿更新，L3 Mild 触发 23 次。多数回合在补偿能影响后续多拍之前已结束，现有数据不足以证明跨拍收敛。2 ms 实际限位约束进入次数、腕力饱和、终止中位数及 R019/R020 → R022 → R023 比较见完整表。[配对结果](../../../results/g1_r023_arch_recovery/comparison.md) · [逐种子及子步诊断](../../../results/g1_r023_arch_recovery/comparison.json) · [补偿曲线数据](../../../results/g1_r023_arch_recovery/adaptation.csv)

## 复跑与回放

- 单变量消融在提交 `883a16a` 上运行 `python -m experiments.diagnose_throw_feedforward`。
- 最终代码可运行 `python -m experiments.verify_throw_gate` 和 `python -m experiments.compare_arch_recovery`。

```powershell
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l3_vision_mild --use-estimator --controller-mode hardened --camera obs_lab_34 --render --episodes 3
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --camera obs_lab_34 --render --episodes 3
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --realism-level l3_vision_moderate --use-estimator --controller-mode hardened --camera obs_lab_34 --render --episodes 3
```
