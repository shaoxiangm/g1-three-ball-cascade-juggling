# Unitree B2-W + G1 半人马（Centaur）三球级联杂耍系统技术报告（v3.0）

- **代码分支**：`feat/centaur-b2w-juggling`（基于 `v2.0-sim2real` 隔离构建，未改动原版 `src/assets/juggler.xml`、`results/g1_r030_v2_release/selected_v2_unified.json` 及 `00_PROJECT.md / 01_ARCHITECTURE.md`）
- **核心架构**：Unitree B2-W 官方 16-DOF 轮足四足底盘（12 腿关节 + 4 轮毂）+ G1 上半身 28-DOF（14-DOF 双臂 + 14-DOF Dex3-1 灵巧手，锁腰），下肢采用纯经典重力补偿 + 姿态/高度 VMC 主动悬架 + 轮毂双模式控制（全下肢执行器施加 `8.1 ms` 一阶机电滞后）；上肢零样本复用冻结版 `v2.0-sim2real` 纯物理级联控制器（无 PPO、无 GPU）。
- **环境说明**：Windows 11 + `.venv`（`mujoco 3.17.0`、`numpy 2.5.4`）；环境中未安装 `matplotlib` 与 `ffmpeg`，因此验收动画通过 `mujoco.Renderer` 导出为已校验 `GIF89a` 文件，时序遥测同步导出全量 `.csv` 与纯 NumPy+zlib 绘制的 `.png` 曲线图。

---

## 1. Phase 1：B2-W + G1 模型拼装与静力学配平（[phase1_statics.json](phase1_statics.json)）

- **资产来源**：从 `unitreerobotics/unitree_mujoco` 导入官方 B2-W MJCF 与网格至 `src/assets/b2w/official/`；轮地碰撞采用等半径平滑圆柱体（`r = 0.113 m, halfwidth = 0.025 m, friction = "1.0 0.005 0.0001"`），轮毂显示网格设为无碰撞；所有 B2-W 执行器配置与上肢相同的 `dyntype="filterexact" dynprm="0.0081"`（腿部 `±200 / ±300 Nm`，轮毂 `±60 Nm`）。
- **雷达防碰抬升支架**：将 G1 `torso_link` 刚性安装于 `b2w_trunk` 上方 `z = +0.405 m`、`x_mount = 0.0000 m`，抬升手掌避开 B2-W 前部激光雷达柱体，消除早期 `left_middle_0_pad <-> b2w_trunk` 干涉。
- **索引零硬编码**：`centaur_b2w/centaur_kinematics.py` 中 `CentaurKinematics` 继承 `G1Kinematics`，将双臂关节扫描严格止于 `torso_link`，并通过 `mj_name2id / jnt_qposadr / jnt_dofadr` 动态绑定全机 73 qpos / 69 dof / 45 actuator。
- **静力学指标 `[已验证]`**：
  - 整机总质量：`108.393 kg`（B2-W 下肢 + 支架 + G1 上半身）
  - 总质心相对四轮支撑中心水平偏移：`-0.20 mm`
  - 前后轴静态载荷分配比：`49.6% : 50.4%`
  - 沉降稳态高度：`b2w_trunk z = 0.6075 m`，`G1 torso z = 1.0125 m`，异常自碰撞：`[]`

---

## 2. Phase 2：纯经典主动悬架与轮毂底层控制器（`8.1 ms` 滞后隔离测试）

`centaur_b2w/lower_body_controller.py`（`B2WLowerBodyController`）在双肩施加 `2.5 Hz, ±15 Nm` 模拟杂耍反作用力矩扰动 5 s（含 `8.1 ms` 一阶滞后）：

| 测试模式 | 关键指标（实测值 `[已验证]`） | 门控要求 | 状态 |
|---|---|---|---|
| **Mode A（驻车锁止）** | 高度漂移 `0.079 cm`、X 漂移 `0.147 cm`、Roll `0.031°`、Pitch `0.098°`、腿/轮峰值力矩 `23.8% / 0.49%` | 不摔无振、`z < 1.5 cm`、`x < 2.0 cm`、`R/P < 1.5°` | **PASS** |
| **Mode B（`0.28 m` X 阶跃追随）** | 终值 `0.2797 m`（误差 `0.033 cm`）、Roll `0.029°`、Pitch `0.327°`（抗点头前馈开启）、Yaw `0.026°`、腿/轮力矩 `28.6% / 7.05%` | 平滑追随、`Pitch < 2.5°` | **PASS** |

---

## 3. Phase 3：浮动基座零样本上肢适配器与 `l1_showcase` 门控

`centaur_b2w/upper_body_adapter.py`（`CentaurCascadeAdapter`）在不修改 `v2.0` 控制核的前提下完成三项关键解耦：
1. **沉降与重放锚定**：`reset()` 先运行 `0.8 s` 球体场外无重力泊车沉降；沉降结束后重置 `data.time = 0.0`，将 `lab_feeder` 通过 `T_w_torso0 @ T_torso_to_feeder` 刚性锚定于稳态躯干，再将三颗球零速归位至双掌心与喂球器。
2. **双层坐标与速度补偿**：构造水平参考系 `(p_torso_ref, R_torso_ref)` 隔离 `3–20 Hz` 悬架弹性抖动（Mode A 为 `0 Hz` 稳态基准，Mode B 平滑追踪 `x_cmd, v_cmd, a_cmd`）；笛卡尔末端速度显式扣除浮动躯干牵连速度 `v_torso + omega_torso × (p_hand - p_torso)`，同时 `tactile_fk` 仅对齐臂编码器名义躯干位置。
3. **动力学耦合关键发现（从 `2/10` 突破至 `9/10`）**：
   - 将躯干焊死于世界系的对照实验达到 `10/10`（`open = 0.318 s`），证实 100% 的早期分歧源于浮动底盘惯性耦合与侧倾反冲；
   - 去除 `cartesian_acceleration` 中带 1 步滞后的 `a_torso_lp` 尖峰、将用于 `mj_mulM` 耦合力矩项 `M_ab * a_base` 的 `base_qacc_lp` 滤波截止设为 `18 Hz`，并将下肢 VMC 悬架刚度适度增强至 `1.4x`（`leg_torque_ratio <= 34.2%`，无 `8.1 ms` 颤振），使 `l1_showcase` Mode A 在正式种子 `100–109` 达到 **`9/10` 满 500 步**（独立开发种子 `20–29: 8/10`、`30–39: 9/10`，30 种子合计 `26/30`）：
     - `full_500`: **`9/10`** | `drops`: `0/10` | `collisions`: `1/10`（`seed=102`, step 60）| `longest / mean clean`: **`410 / 366.6`**
     - `wrist_peak`: **`38.8%`** | `limit_violations`: **`0/10`** | `max_roll / max_pitch`: **`0.34° / 0.24°`** | `max_z_drift`: **`0.22 cm`** （见 [phase3_l1_mode_a.json](phase3_l1_mode_a.json)）

---

## 4. Phase 4：全 5 档真实度基准压测与 Mode B 移动追球/抗推验收（种子 `100–109`）

### 4.1 Benchmark 1：Mode A（驻车主动悬架）vs 固定基座 `v2.0-sim2real` 横向对比（[phase4_benchmarks.json](phase4_benchmarks.json)）

| 真实度档位 | 平台 | 满 500 步 | 掉球率 | 碰撞率 | 最长 / 平均净级联 | 中位步数 | 腕峰力矩 | 越限 | 底盘 Roll / Pitch | Z 漂移 | 腿 / 轮峰值力矩 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | 固定 `v2.0` | 10/10 | 0% | 0% | 411 / 411.0 | 500.0 | 41.5% | 0/10 | — | — | — |
| `l1_showcase` | **Centaur A** | **9/10** | **0%** | 10% | **410 / 366.6** | **500.0** | **38.8%** | **0/10** | 0.34° / 0.24° | 0.22 cm | 34.2% / 3.8% |
| `l2_mild` | 固定 `v2.0` | 2/10 | 40% | 40% | 411 / 82.1 | 75.0 | 97.3% | 2/10 | — | — | — |
| `l2_mild` | **Centaur A** | **1/10** | 60% | 30% | **410 / 49.3** | **79.0** | **85.3%** | **2/10** | 0.60° / 0.37° | 0.27 cm | 60.6% / 5.9% |
| `l3_vision_mild` | 固定 `v2.0` | 3/10 | 20% | 50% | 410 / 123.0 | 77.5 | 61.0% | 0/10 | — | — | — |
| `l3_vision_mild` | **Centaur A** | **1/10** | 50% | 40% | **410 / 54.4** | 75.0 | 96.0% | 2/10 | 0.49° / 0.52° | 0.44 cm | 69.9% / 16.2% |
| `l3_vision_moderate` | 固定 `v2.0` | 2/10 | 50% | 30% | 411 / 93.5 | 79.5 | 98.9% | 1/10 | — | — | — |
| `l3_vision_moderate` | **Centaur A** | 0/10 | 40% | 60% | 0 / 0.0 | 73.5 | 100.0% | 1/10 | 0.59° / 0.70° | 0.31 cm | 59.0% / 12.6% |
| `l2_moderate` | 固定 `v2.0` | 0/10 | 90% | 10% | 0 / 0.0 | 55.0 | 94.3% | 3/10 | — | — | — |
| `l2_moderate` | **Centaur A** | 0/10 | 90% | 10% | 0 / 0.0 | 46.0 | 96.6% | 4/10 | 1.62° / 0.65° | 0.84 cm | 100.0% / 14.4% |

- CPU 实时率（`8 核 Intel/Windows, OMP=1` 单进程单局平均）：`0.60x – 0.76x` 实时速度。

### 4.2 Benchmark 2：Mode B（轮毂 X 向主动追球、外力推搡与噪声实测，种子 `100–109`）

| 场景 | 模式 | 满步局数 | 掉球 | 碰撞 | 最长 / 平均净级联 | 中位步数 | 最大 X 位移 | 峰值 Pitch / Roll | 腿 / 轮力矩 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2a** 持续 X 漂移 `0.15 m/s²` (`15 s / 750` 步) | Mode A | 1/10 | 80% | 10% | 660 / 486.4 | 615.0 | 1.35 cm | 0.46° / 0.69° | 64.9% / 9.5% |
| **2a** 持续 X 漂移 `0.15 m/s²` (`15 s / 750` 步) | **Mode B** | **2/10** | 70% | 10% | **660 / 500.7** | **626.5** | **13.10 cm** | **0.60° / 0.73°** | 81.4% / 14.6% |
| **2b** `60 N, 0.2 s` 躯干前推 (`t=3.5 s`, 500 步) | Mode A | 9/10 | 0% | 10% | 410 / 366.6 | 500.0 | 1.65 cm | 0.39° / 0.35° | 34.2% / 4.7% |
| **2b** `60 N, 0.2 s` 躯干前推 (`t=3.5 s`, 500 步) | **Mode B** | **9/10** | **0%** | 10% | **410 / 367.8** | **500.0** | **9.80 cm** | **0.38° / 0.35°** | 34.3% / 5.3% |
| **2c** `l2_mild` (500 步) | Mode B | 1/10 | 50% | 40% | 410 / 51.6 | 73.5 | 13.82 cm | 0.60° / 0.63° | 87.1% / 9.9% |
| **2c** `l3_vision_mild` (500 步) | Mode B | 1/10 | 50% | 40% | 408 / **91.1** | 74.5 | **16.06 cm** | 0.88° / 0.50° | 55.7% / 15.3% |

- **实事求是的 Mode B 分析**：
  1. 在 **2b 外力推搡**中，Mode B 在 `60 N` 冲量下通过轮毂滚行与主动悬架平稳耗散能量并继续接球（`9/10` 满 500 步、`Pitch = 0.38°`）；
  2. 在 **2c `l3_vision_mild`** 中，Mode B 通过 `<= 16.06 cm` 平滑滚行追接 X 偏球，将 10 局平均无碰撞级联步数从 Mode A 的 **`54.4`** 提升至 **`91.1`（`+67%`）**；但在 `l2_mild` 下因执行器滞后与编码器噪声交互，满步率维持 `1/10`（平均净级联 `51.6` vs Mode A `49.3`）；
  3. 在 **2a 持续 X 漂移**中，Mode B 将中位存活步数和平均净级联分别由 `615.0 / 486.4` 提升至 `626.5 / 500.7`（典型局如 `seed=109` 跑满 `750/750` 步、`660` 步净级联、`Pitch = 0.21°`），但因 `mode_b_max_accel = 0.38 m/s²` 的平滑限制以保护抛球相对弹道，面对持续二阶加速度风场时仍有部分种子在 `t > 12 s` 后随累积速度差超限而掉球。

---

## 5. Phase 5：可视化交付物索引与本地复现命令

- **本地演示动图（均通过 `GIF89a` 文件头校验；按 `.gitignore` 保留于本地 `results/centaur_b2w/media/` 不推送大文件，可用下方 `centaur_b2w.eval_cli --render` 或 `centaur_b2w.render_and_plot` 本地复现）**：
  - [mode_a_l1_overview.gif](media/mode_a_l1_overview.gif) (`4267.0 KB`, `l1_showcase`, Mode A, `seed=101`, `obs_lab_34`, `500/500`, `410` 净级联)
  - [mode_a_side_closeup.gif](media/mode_a_side_closeup.gif) (`3757.3 KB`, `l1_showcase`, Mode A, `seed=101`, `obs_side` 侧面近景展示零点头悬架)
  - [mode_a_noisy_best.gif](media/mode_a_noisy_best.gif) (`4270.4 KB`, `l3_vision_mild`, Mode A, `seed=101`, `obs_lab_34`, `500/500`, `410` 净级联)
  - [mode_b_active_chase.gif](media/mode_b_active_chase.gif) (`6383.1 KB`, `l1_showcase` + 漂移 `0.15 m/s²`, Mode B, `seed=109`, `750/750`, `660` 净级联, `dx=5.68 cm`)
  - [mode_b_push_recovery.gif](media/mode_b_push_recovery.gif) (`4239.1 KB`, `l1_showcase` + `60 N` 推搡, Mode B, `seed=101`, `500/500`, `410` 净级联, `dx=8.50 cm`)
- **遥测数据与图表**：
  - Mode A 遥测：[telemetry_mode_a.csv](telemetry_mode_a.csv) | [telemetry_mode_a.png](telemetry_mode_a.png)
  - Mode B 遥测：[telemetry_mode_b.csv](telemetry_mode_b.csv) | [telemetry_mode_b_chase.csv](telemetry_mode_b_chase.csv) | [telemetry_mode_b.png](telemetry_mode_b.png)
  - 媒体与实验元数据：[media_manifest.json](media_manifest.json) | [phase4_summary.md](phase4_summary.md)
