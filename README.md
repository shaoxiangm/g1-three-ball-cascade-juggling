# Unitree G1 三球级联杂耍

**简体中文** · [<kbd>English</kbd>](./README.en.md)

G1 上半身锁腰，双臂通过 Dex3-1 三指手与沙球的 MuJoCo 原生接触完成级联。控制器使用解析抛物线先验和六自由度笛卡尔逆运动学，课程学习依次训练单臂单球、双臂交接单球，在 R018 完成无噪声展示封版后，经 R019–R030 推进真机噪声、延迟视觉与 Dex3-1 三指动态深碗控球重构，在 R030 完成 `v2.0-sim2real` 封版。

## 验收里程碑

| 版本 | 配置 | 掉球率 | 验收结果 |
|---|---|---:|---|
| [R010](docs/ai/rounds/R010_report.md) | Phase 1 学习策略 | 0% | 连续达标接回 10 次，平均落点误差 0.72 cm |
| [R014](docs/ai/rounds/R014_report.md) | Phase 2 学习策略 | 0% | 10/10 局跑满，交替接回率 89.8% |
| [R016](docs/ai/rounds/R016_report.md) | Phase 3 零残差，`steady + ideal` | 10% | 9/10 局跑满，零空中碰撞，最长级联 449 步 |
| [R018](docs/ai/rounds/R018_report.md) | Phase 3 零残差，`feeder + realistic` (`v1.0-showcase`) | 0% | 10/10 局跑满，零空中碰撞，每局连续级联 412 步 |
| [R030](docs/ai/rounds/R030_report.md) | Phase 3 `hardened + selected_v2_unified.json` (`v2.0-sim2real`) | 0%–50% | 单一配置在正式 `100–109` 同时打通 `l1 10/10`、`l2_mild 2/10`、`l3_vision_mild 3/10`、`l3_vision_moderate 2/10` |
| [`v3.0-centaur`](results/centaur_b2w/CENTAUR_RESULTS.md) | Unitree B2-W 轮足底盘 + G1 上半身半人马（44-DOF） | 0% (`L1`) | `l1_showcase` Mode A `9/10` 满 500 步；Mode B `60 N` 前推 `9/10`；`l3_vision_mild` 净级联 `54.4 -> 91.1` |

Phase 3 使用种子 100–109，每局最多 500 步。R016 的初始 XY 扰动为逐轴 ±0.30 mm。R018 的掌中球初始 XY 扰动为 ±0.03 mm，第三球由喂球器托杯定位。[逐种子输出](results/g1_r018_showcase/feeder_realistic.md)

R017 从 Phase 2 迁移到 Phase 3 时出现负迁移。新增 300 万步训练后，最佳检查点在固定十种子中 0/10 局跑满，8/10 局掉球，2/10 局出现空中碰撞，表现低于 R016 零残差基线。[R017 报告](docs/ai/rounds/R017_report.md)

## 四阶段演示

| R010 · 单臂单球 | R014 · 双手交替抛接 | R016 · 三球级联 | R030 · 带噪三球级联 |
| :---: | :---: | :---: | :---: |
| <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R010_phase1_single_arm.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R010_phase1_single_arm.gif" alt="R010 单臂单球" width="175"></a> | <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R014_phase2_alternating.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R014_phase2_alternating.gif" alt="R014 双手交替抛接" width="175"></a> | <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R016_phase3_steady_ideal.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R016_phase3_steady_ideal.gif" alt="R016 三球级联" width="175"></a> | <a href="results/g1_r030_v2_release/gifs/v2_unified_l3_vision_moderate_s100_full500_step500.gif"><img src="results/g1_r030_v2_release/gifs/v2_unified_l3_vision_moderate_s100_full500_step500.gif" alt="R030 带噪三球级联" width="175"></a> |

R030 为 v2.0 在 `L3 Vision Moderate` 下的单次成功回放，种子 100 跑满 500 步。点击任意动图可查看原图。

## Sim-to-Real 噪声压测与 `v2.0-sim2real`（R019–R030）

* **压测基准（R019/R020）**：在锁腰、无掌内滑移真值、无物理参数泄露红线下，注入电机力矩/齿槽抖动、通信延迟、编码器零偏/噪声、物理装夹漂移（`l2_mild` / `l2_moderate`），以及 100 Hz / 16 ms（`l3_vision_mild`）与 60 Hz / 24 ms 叠加强干扰（`l3_vision_moderate`）离散延迟噪声相机 + 卡尔曼估计；全部 14 个 Dex3-1 手指执行器均挂载同等级 `L2Disturbance(..., include_fingers=True)`。
* **核心控制器重构（R021–R030）**：摘除滑移作弊并引入加权阻尼 IK（R023）、定位 `aim_lock` / 驻留时序根因（R024）、二阶参考/腕部带宽隔离与速度匹配柔顺接球（R025）、Dex3-1 动态深碗三指摇篮与雅可比联合前馈标定（R027–R029），并依控制器已知硬件传感态（`self.vision_settings is not None`）合法统一默认配置 [`results/g1_r030_v2_release/selected_v2_unified.json`](results/g1_r030_v2_release/selected_v2_unified.json)。

### `v2.0-sim2real` 单一配置 5 档正式十种子（`100–109`）验收表

| 压测档位 | 满 500 步 | 掉球率 | 空中碰撞率 | 最长 / 平均净级联 | 中位步数 | 越限局数 | 腕峰力矩 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | **10/10** | 0% | 0% | 411 / 411.0 | 500.0 | 0/10 | 41.5% |
| `l2_mild` | **2/10** | 40% | 40% | 411 / 82.1 | 75.0 | 2/10 | 97.3% |
| `l3_vision_mild` | **3/10** | 20% | 50% | 410 / 123.0 | 77.5 | 0/10 | 61.0% |
| `l3_vision_moderate` | **2/10** | 50% | 30% | 411 / 93.5 | 79.5 | 1/10 | 98.9% |
| `l2_moderate` | 0/10 | 90% | 10% | 0 / 0.0 | 55.0 | 3/10 | 94.3% |

完整逐种子数据与回归说明见 [R030 收官报告](docs/ai/rounds/R030_report.md) 与 [v2.0 正式验收表](results/g1_r030_v2_release/formal_acceptance.md)。

## `v3.0-centaur`：Unitree B2-W 轮足底盘 + G1 上半身半人马杂耍系统

在保留固定基座 `v2.0-sim2real` 全套代码与回归基线零改动的隔离目录（`centaur_b2w/`、`src/assets/b2w/`、`results/centaur_b2w/`）下，将 G1 上半身刚性搭载至官方 Unitree B2-W 四足轮式底盘（`x_mount = 0.0 m, z_mount = +0.405 m`，整机 `108.393 kg`，前后静载比 `49.6% : 50.4%`），形成 **44-DOF 半人马杂耍系统**：

* **全经典下肢 + 零样本上肢适配（零 GPU、零 PPO 训练）**：B2-W 16-DOF 下肢（12 腿关节 + 4 轮毂，全部施加 `8.1 ms` 一阶滞后）采用重力补偿 + VMC 主动悬架 + 轮毂双模式控制（**Mode A** 驻车锁止 / **Mode B** 平滑 X 向追球与抗点头前馈）；上肢通过 [upper_body_adapter.py](centaur_b2w/upper_body_adapter.py) 在沉降泊车锚定、`0 Hz` 水平虚拟参考系、躯干牵连速度扣除及 `18 Hz` `M_ab*a_base` 耦合惯量滤波下，零样本复用 `v2.0-sim2real`（`selected_v2_unified.json`）14-DOF 双臂与 14-DOF Dex3-1 动态深碗手指控制器。

### `v3.0-centaur` 核心实测成绩（正式未见种子 `100–109`）

| 测试场景与模式 | 满步局数 | 掉球 / 碰撞 | 最长 / 平均净级联 | 中位步数 | 底盘 Roll / Pitch | 最大 X 位移 |
|---|---:|---:|---:|---:|---:|---:|
| `l1_showcase` · Mode A（500 步） | **9/10** | **0%** / 10% | **410 / 366.6** | 500.0 | **0.34° / 0.24°** | 0.49 cm |
| `l2_mild` · Mode A（500 步） | **1/10** | 60% / 30% | 410 / 49.3 | 79.0 | 0.60° / 0.37° | 0.75 cm |
| `l3_vision_mild` · Mode A（500 步） | **1/10** | 50% / 40% | 410 / 54.4 | 75.0 | 0.49° / 0.52° | 0.74 cm |
| `l3_vision_mild` · **Mode B 追球**（500 步） | **1/10** | 50% / 40% | 408 / **91.1** | 74.5 | 0.50° / **0.88°** | **16.06 cm** |
| **Mode B `60 N, 0.20 s` 躯干前推**（`t=3.5 s`, 500 步） | **9/10** | **0%** / 10% | **410 / 367.8** | 500.0 | 0.35° / **0.38°** | **9.80 cm** |
| **Mode B 持续 `0.15 m/s²` X 漂移追球**（`15 s / 750` 步） | **2/10** *(vs A 1/10)* | 70% / 10% | **660 / 500.7** *(vs A 486.4)* | **626.5** *(vs A 615.0)* | 0.73° / **0.60°** | **13.10 cm** |

详细分阶段验证、5 档横向对比与遥测数据见 [CENTAUR_RESULTS.md](results/centaur_b2w/CENTAUR_RESULTS.md) 与 [phase4_summary.md](results/centaur_b2w/phase4_summary.md)。

| Mode A 静立级联遥测（`l1_showcase`, Seed 101） | Mode B `60 N` 前推恢复遥测（`t=3.5 s`, Seed 101） |
| :---: | :---: |
| <a href="results/centaur_b2w/telemetry_mode_a.png"><img src="results/centaur_b2w/telemetry_mode_a.png" alt="Mode A Telemetry" width="380"></a> | <a href="results/centaur_b2w/telemetry_mode_b.png"><img src="results/centaur_b2w/telemetry_mode_b.png" alt="Mode B Telemetry" width="380"></a> |

### `v3.0-centaur` PowerShell 交互演示命令（均已 `--episodes 1` 验证通过）

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m centaur_b2w.eval_cli --realism-level l1_showcase --lower-mode A --episodes 1 --seed-start 101 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m centaur_b2w.eval_cli --realism-level l1_showcase --lower-mode B --episodes 1 --seed-start 109 --max-steps 750 --world-x-drift-accel 0.15 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m centaur_b2w.eval_cli --realism-level l1_showcase --lower-mode B --episodes 1 --seed-start 101 --push-force-x 60.0 --push-time-s 3.5 --camera obs_lab_34 --render
```

## 安装与复现

在 Windows PowerShell 的仓库根目录执行。使用 Python 3.13（多线程/并行环境设 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`）。

```powershell
py -3.13 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m experiments.verify_throw_gate
& '.\.venv\Scripts\python.exe' -m experiments.r030_v2_release
```

## 一键展示与回放命令（`obs_lab_34` / `obs_front`）

### `v2.0-sim2real` 单一统一配置（`selected_v2_unified.json`，`obs_lab_34` 机位）

将 `--episodes 1` 改为 `--episodes 10` 可连续播放全部正式种子 `100–109`：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l1_showcase --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
```

### `v1.0-showcase` 双机位展示（`legacy`）

```powershell
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_lab_34 --render --episodes 1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_front --render --episodes 1
```

`results/` 收录 Markdown、CSV、JSON 实验证据。R010 和 R014 的最佳权重与配套归一化文件可保存在本地。发布前运行 `python scripts/check_release.py` 检查暂存区与可达历史的凭据迹象和 50 MB 单文件限制。

## 开源许可证

项目原创软件及配套技术文档采用 [MIT 许可证](LICENSE)。第三方机器人模型、网格及其衍生材料适用各自的上游许可证，详见[第三方许可声明](THIRD_PARTY_NOTICES.md)。
