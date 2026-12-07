# R004 Report · 部分完成

- 本轮开始时 HEAD：`66aee9d79fc9c110e39fff8f15f29f7e28925f68`
- 资产与控制器：`e5ce1e79708610fba6d60ca910308e928b5386dc`
- 最终验证代码：`96040a87296fec1a43f102a9bd4488bd26b1e6aa`
- 环境：本机 Windows，Python 3.13.9，MuJoCo 3.17.0。

## 资产、光照与机位

Menagerie 的提交 `526cc497b73413ecd990200b926be9357c6e6b26` 含 xArm7，未收录 Ability Hand。左右手使用 PSYONIC 官方 API 仓库提交 `26ca07956df2caa471b935b6dafd2ced40c887a8` 的原厂 STL 与参考 URDF。脚本按固定版本下载 32 个源文件，并携带上游许可。 [Menagerie xArm7](https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7) · [PSYONIC 双手资产](https://github.com/psyonicinc/ability-hand-api/tree/26ca07956df2caa471b935b6dafd2ced40c887a8/URDF)

场景将工业网格调整朝向和尺寸后绑定到原有的演示关节链，继承 R003 的动力学及接触几何。模型含 18 项网格资产、40 个视觉网格实例，后者的两项碰撞掩码均为 0。手部透明胶囊体和椭球承托球，模型的等式约束数为 0。暗蓝灰棋盘格使用 0.1 镜面系数和 0.05 反射率。固定相机在旋转 90° 的机座中保留指定的局部坐标，使镜头前向与演示坐标一致。

## 15 秒无界面与原速窗口

```powershell
python -m experiments.demo_juggling --headless --seconds 15 --verify-cascade
python -m experiments.demo_juggling --seconds 15 --verify-cascade
```

原生窗口用 15.000 s 墙钟时间运行 15.000 s 仿真，完成 438 次状态更新。两项测试各完成 48 次接回，三个球分别接回 16 次，掉球、空中碰撞和节拍偏差均为 0。抛球拍间隔为 0.312 s，46 次完整飞行实测为 0.608–0.680 s。相对离手时掌心的峰值为 0.392–0.550 m，均值 0.412 m，45 次落在目标区间。较高的一次峰值和最大离手速度误差 1.714 m/s 仍需复核。R001 三阶段课程冒烟通过。

## 零空间姿态检查

启动 IK 在位置与姿态求解后，用零空间投影吸引肩、上臂和前臂关节向镜像的姿态参考收敛，运行时保留关节姿态吸引和阻尼项。每 30 ms 取样，左、右肘向外位置均值由 R003 的 0.231、0.233 m 增至 0.273、0.265 m。分别有 162、127 个样本位于相应肩线外，共各 500 个样本。架肘偏置已生效，全周期保持肘在肩线外侧未达成。

## R004 续轮 · G1 上半身与 RL 管线 · 完成

本节保留上方工业臂版本的历史。续轮起点为 `57776b198c6fd6da5f1915c11b3d702539142307`。G1 实现提交为 `2022547`，原生字幕与最终验证代码为 `bfd58736bfdc999ff39845c97217fb436b9b7687`。验证使用本机 Windows Python 3.13.9、MuJoCo 3.17.0。

### 资产与共享模型

从 Menagerie 固定提交 `526cc497b73413ecd990200b926be9357c6e6b26` 取得 `g1_with_hands.xml`、BSD-3-Clause 许可证和 49 个 STL。运行场景删去腿和腰部的自由度，固定骨盆于 0.85 m。G1 场景编译出 37 个纯视觉网格实例，14 个臂关节和 14 个指关节各有执行器，等式约束数为 0。备用球在 Phase 1–2 借由无重力且无碰撞的状态停放。 [Menagerie G1 资产与许可](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1)

共享层从腕部站点的祖先链和关节执行器传动映射解析左右臂及三指。初始工作空间设在 `x=0.25 m, y=±0.16 m, z=0.92 m` 附近。运行控制使用平移和旋转雅可比、肘部姿态的零空间参考，以及随接触状态变化的手指刚度。演示使用经 G1 接触校准的固定预置开场。

### 验证

| 验证 | 结果 |
|---|---|
| `python scripts/fetch_g1_assets.py` | 源模型、许可证和 49 网格全部就绪，重复运行可复用本地文件。 |
| `python -m experiments.demo_juggling --headless --seconds 10 --verify-cascade` | 10.000 s 接回 34 次，各球 11、12、11 次。零掉球、零空中球间碰撞、零节拍偏差。32 次完整飞行实测 0.576–0.594 s。 |
| `python -m experiments.smoke_all_phases` | 46/6 维、静置停放、相同种子的重置与步进、单臂真实接球、双臂交接评分及球间碰撞检测通过。 |
| `python -m src.eval --phase 3 --render --episodes 1` | 原生窗口使用 obs_front，HUD 更新。种子 100 的零动作基线第 55 步掉球，报告判定 FAIL 后窗口自动退出，进程正常完成。 |
| Phase 3 PPO 短跑 | `python -m src.train --phase 3 --total-timesteps 64 --n-steps 32 --batch-size 16 --seed 0` 成功完成。用 `python -m src.eval --phase 3 --model-path <run>/best_model.zip --episodes 1` 重新加载模型和同目录 `vec_normalize.pkl`，评估统计冻结且关闭奖励归一化。短跑检查点第 50 步掉球，未通过正式策略阈值。 |

本机 MuJoCo 3.17 使用原生图像叠加显示中文 HUD，缺少中文字体时回退到文本 HUD。评估默认三局，完整固定种子组使用 `--episodes 10`。R001 与 G1 保持网络张量尺寸，关节定义、工作空间和接触动力学已经变化，策略效果需重新评估。
