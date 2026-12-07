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
