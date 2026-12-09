部分完成。严格停用 PPO 与耗时 CMA-ES，冻结代码提交 **`8293d1b`**。针对 R027 遗留的两大瓶颈——浅手指（`0.33 rad`）未扣住 2 号球导致 `ScoopArc` 仍空飘 `11–12 mm`，以及中度噪声下腕峰飙至 `92.7%–98.7%`——本轮完成：(1) 牛顿-雅可比逐拍解耦标定（`finger_opening_dv`、`finger_feeder_dv`、`finger_return_dv`）+ 起手温和摇篮隔离，在不触碰 XML 且全程启用 `L2Disturbance(..., include_fingers=True)` 下，将 `DeepCradle`（`im=1.05, thumb=0.50, ol=0.082 s`）2 号球 `ScoopArc` 微空飘压低至 **`0.00–2.28 mm`**（远低于 `4.5 mm` 目标），`L1` 维持开发 **`30/30`**、正式 **`10/10`** 零碰撞零越限；(2) `CATCH/RECOVER` 带宽隔离滤波（`ModB`：`catch_wrist_filter_wn=32`, `catch_ref_filter_wn=38`, `ref_filter_wn=34`, `wrist_lead_scale=0.72`, `catch_limit=0.102`）压低手腕尖峰并斩断大部分 `l3_vision_mild` 交叉碰撞；(3) 经 30 开发种子（`20–49`）正交消融自动门控选中 **`R028 Final`（`DC + ModB`）**，受扰动合计满步达 **`19/90`**（均净级联和 **`297.2`**、总碰撞腰斩 **`36 -> 19`**、`l3_vision_mild 11/30` 满步且碰撞仅 `3/30`、`l3_vision_moderate` 突破至 `1/30` `410/34.8`）。在未见正式种子 `100–109` 上，`L1 legacy` 与 R018 逐比特一致（`True`），`R028 Final` 将 `l3_vision_mild` 碰撞率从 `60%` 压至 **`20%`**（`2/10` 满步、`76.6%` 腕峰）、`l3_vision_moderate` 最长净级联从 `39` 跃升至 **`314` 步**、`l2_moderate` 腕峰压至 **`86.8%`**（越限 `4/10 -> 1/10`）；但 `ModB` 的偏强平滑在 `l2_mild` 正式集 `100–109` 上与物理/手指漂移叠加引发掉球回落（`0/10`，`DC Only` 为 `2/10`），全档稳定泛化尚未完全达成。

## 1. 基线、环境与红线审计

- `[已验证]` 本轮开始时 HEAD：`79bf3aa`（`R027: report`）；工作区保留既有未提交状态（`D results/figures_videos/*.gif` 与 untracked `docs/resources/*.md`），本轮全程未修改。
- `[已验证]` 冻结代码提交：**`8293d1b`**（`8293d1b59c3f9a9d1d0105d7c24033a1e9f81920`，`R028: DeepCradle feedforward calibration and moderate wrist filter`）；全部回归、物理取证、30 种子消融复核与正式 `100–109` 验收均基于此冻结代码运行。
- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（8 核 CPU，强制 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 红线合规性：
  - 未修改 `00_PROJECT.md`、`01_ARCHITECTURE.md` 与 `src/assets/juggler.xml`；腰部自由度保持锁定；
  - R019/R020 定义的所有 L2/L3 噪声、延迟、丢帧与物理漂移幅值 100% 保留；`L2Disturbance(self.kin, l2_settings, effects, include_fingers=self.finger_cradle)` 全程激活 14 个 Dex3-1 手指驱动器的等价 L2 噪声与漂移；
  - 仅在 `ModFilter` 探索时加入的 `mod_fps_filter` 检查 `VisionSettings.fps`（已知相机硬件帧率，且最终被 30 种子门控剔除未进入 `R028 Final`）；L3 全程不读球真值，L2 不读隐藏物理漂移参数；
  - 所有调优与选优严格限定于开发种子 `30–39`（初筛）与 `20–49`（终选）；正式种子 `100–109` 仅在提交 `8293d1b` 冻结后运行一次。

---

## 2. 第一步：深碗包络（`DeepCradle`）+ 起抛前馈联合标定与物理机理取证

### 2.1 工程实现与收敛发现（`30–39` -> `20–49`）

1. `[已验证]` **起手静置捏球与接球兜球解耦**：直接把全段 `finger_cradle_im = 1.00–1.05` 与 `close_delay_s = 0.0` 施加到 `t = 0` 的开球抛（`hand.incoming_flight is None`），会把种子间初始小球静置微偏捏放大，导致 `open 0/1` 提前 `-40..-87 ms` 离手并在 `L1` 上崩盘（`4/10`）。在 `_command_fingers` 新增可选起手专用摇篮参数（`finger_opening_cradle_thumb=0.33`、`finger_opening_cradle_im=0.33`、`finger_opening_thumb2_scale=0.25`、`finger_opening_close_delay_s=0.023`、`finger_opening_open_lead_s=0.047`），仅在 `hand.incoming_flight is None` 时沿用温和 R027 开球姿态，而在所有接球与 `ScoopArc` 兜球（`incoming_flight is not None`）阶段全量启用赤道包络 **`DeepCradle`**（`thumb=0.50, thumb2_scale=1.00, im=1.05, kp: 0.55 -> 3.15, open_lead_s=0.082, open_kp=4.6`）。
2. `[已验证]` **逐拍解耦前馈重标定**：在 `_begin_scoop` 新增 `finger_feeder_dv`（区分 `flight.from_feeder` 2 号球回抛与稳态 `return`），用 `experiments/r028_calibrate_deep_cradle.py` 对 `open0 / open1 / feeder` 做 3×3 雅可比牛顿求解并迭代稳态 `return_dv`（得 `dc_im105_t50_ol82`：`open_dv=[[-0.00394, 0.02809, 0.00761], [0.01129, -0.11802, 0.24537]]`、`feeder_dv=[-0.10012, -0.17985, 0.26494]`、`return_dv=[-0.0212, 0.02337, 0.04455]`），使 **`l1_showcase` 在开发 30 种子（`20–49`）取得 `30/30` 满 500 步、0 掉球、0 碰撞、0 越限、首轮最小球心距 `116.71 mm`、腕峰 `41.5%`**。

### 2.2 物理机制取证对比（开发种子 `30–39`）

运行命令：`.\.venv\Scripts\python.exe -m experiments.r028_physics_forensics`（[`physics_forensics.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/physics_forensics.md)、[`physics_forensics.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/physics_forensics.json)）。

| 档位 | 方案 | 满步 | 掉球 / 碰撞 | 2号球微空飘 (均 / 最大 mm) | 离手滞后 (ms) | Y内向偏移 均(标准差) (mm) | `dv_in` (m/s) | `dv_z` (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | R025-SoftBase | 10/10 | 0 / 0 | 11.54 / 11.54 | +20.3 | +6.8 (9.7) | +0.045 | -0.268 |
| `l1_showcase` | R027 Final | 10/10 | 0 / 0 | 11.50 / 11.50 | +20.1 | +6.4 (10.5) | +0.040 | -0.249 |
| `l1_showcase` | R028 DC Only | 10/10 | 0 / 0 | **0.09 / 0.09** | +21.2 | +6.9 (**5.5**) | +0.055 | -0.324 |
| `l1_showcase` | **R028 Final (`DC+ModB`)** | 10/10 | 0 / 0 | **0.00 / 0.00** | +21.3 | +7.0 (**5.5**) | +0.061 | -0.324 |
| `l2_mild` | R025-SoftBase | 3/10 | 3 / 4 | 11.44 / 13.15 | +20.8 | +8.8 (17.3) | +0.044 | -0.255 |
| `l2_mild` | R027 Final | 4/10 | 4 / 2 | 12.04 / 14.05 | +20.3 | +9.1 (16.2) | +0.041 | -0.258 |
| `l2_mild` | R028 DC Only | 2/10 | 6 / 2 | **1.31 / 3.82** | +19.4 | +5.9 (10.2) | +0.030 | -0.374 |
| `l2_mild` | **R028 Final (`DC+ModB`)** | 2/10 | 6 / 2 | **1.13 / 2.23** | +21.6 | +3.2 (18.7) | +0.016 | -0.311 |
| `l3_vision_mild` | R025-SoftBase | 3/10 | 4 / 3 | 11.21 / 12.84 | +21.8 | +7.2 (16.9) | +0.053 | -0.301 |
| `l3_vision_mild` | R027 Final | 5/10 | 2 / 3 | 11.04 / 13.50 | +21.8 | +5.7 (15.2) | +0.027 | -0.264 |
| `l3_vision_mild` | R028 DC Only | 1/10 | 7 / 2 | **1.45 / 3.87** | +23.2 | +4.1 (13.2) | +0.001 | -0.345 |
| `l3_vision_mild` | **R028 Final (`DC+ModB`)** | **5/10** | 5 / **0** | **0.93 / 2.28** | +22.9 | +7.1 (**6.9**) | +0.051 | -0.351 |

- `[已验证]` 核心物理目标达成：2 号球 `ScoopArc` 微空飘在三档全部从 **`11.04–14.05 mm`** 压低至 **`0.00–2.28 mm`**（`<= 4.5 mm`），`l3_vision_mild` 水平离手离散标准差从 `15.2–16.9 mm` 降至 **`6.9 mm`**、直接将 `30–39` 空中碰撞清零（`0/10`）。

---

## 3. 第二步：中度噪声腕峰抑制与 30 种子（`20–49`）正交消融

### 3.1 子步诊断与滤波器设计

1. `[已验证]` 2 ms 子步定位：`selected_softbase.json` 长期设置 `ref_recover_only=True` 与 `wrist_filter_catch_only=True`（`wn=42.0`），导致 `l3_vision_moderate`（60 Hz, 3–5 mm）在 `CATCH` 中直接承受位置阶跃、在 `CATCH->LOAD` 切换瞬间触发腕力骤冲（`0.949` at `t=1.326s`），且 `release_lead` 放大 `dq` 噪声。
2. `[已验证]` 单个开关剥离验证：单纯延长 `wrist_load_filter_s` 或过度滤波测量速度（`catch_vel_filter_tau >= 0.003`）会引发 `L1` 滞后掉球；真正零破坏 `L1` 且高效降峰的是 `catch_wrist_filter_wn=32`（`acc=42`）、`catch_ref_filter_wn=38`（`acc=24`）、`wrist_filter_wn=34`（`acc=46`）、`ref_filter_wn=34`（`acc=20`）、`catch_only_wrist_lead=True, wrist_lead_scale=0.72` 与微收 `catch_limit=0.102` 的组合 **`ModB`**（在 `30–39` 上将 `l3_vision_mild` 腕峰压至 `53.5%` 并获 `5/10`、`l2_moderate` 腕峰压至 `77.4%`）。

### 3.2 30 种子（`20–49`）正交消融与自动门控结果

脚本：`experiments/r028_ablation_dev30.py`，结果：[`ablation_dev30.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/ablation_dev30.json)（8 组 × 4 档 × 30 种子 = 960 局，全部 8/8 通过 `L1 30/30` 零碰撞零越限门控）。

| 消融方案 | `l1_showcase` (Full / WF) | `l2_mild` (Full / Clean / Coll / Drop / WF) | `l3_vision_mild` (Full / Clean / Coll / Drop / WF) | `l3_vision_moderate` (Full / Clean / Coll / WF) | 合计 Full / Mean和 / 总碰撞 |
|---|---|---|---|---|---|
| `R027 Final` | `30/30` (`38.5%`) | **`9/30`** (`413/125.2`, `10`, `11`, `92.6%`) | `7/30` (`413/127.5`, `10`, `13`, `96.2%`) | `0/30` (`194/8.9`, `16`, `97.5%`) | `16/90` / `261.7` / `36` |
| `DeepCradle Only` | `30/30` (`41.5%`) | `6/30` (`411/83.4`, `8`, `16`, `95.3%`) | `7/30` (`411/106.6`, **`3`**, `20`, `95.1%`) | `0/30` (`82/9.2`, `7`, `96.5%`) | `13/90` / `199.1` / **`18`** |
| `DC + ModA` | `30/30` (`44.8%`) | `7/30` (`411/95.7`, `10`, `13`, `100.0%`) | `10/30` (`411/142.8`, `4`, `16`, `98.9%`) | **`1/30`** (**`411/39.8`**, `6`, **`95.8%`**) | `18/90` / `278.3` / `20` |
| **`DC + ModB` (`R028 Final`)** | **`30/30` (`43.5%`)** | `7/30` (`411/95.6`, `10`, `13`, `99.0%`) | **`11/30`** (**`411/166.9`**, **`3`**, `16`, `96.0%`) | **`1/30`** (`410/34.8`, **`6`**, `96.2%`) | **`19/90` / `297.2` / `19`** |
| `DC + ModA + AC` | `30/30` (`44.8%`) | `6/30` (`412/84.9`, `9`, `15`, `100.0%`) | `9/30` (`412/140.0`, `3`, `18`, `93.8%`) | `0/30` (`293/33.0`, `6`, `97.7%`) | `15/90` / `257.9` / `18` |
| `DC + ModB + AC` | `30/30` (`43.5%`) | `8/30` (`412/109.7`, `11`, `11`, `99.0%`) | `10/30` (`412/155.0`, `3`, `17`, `97.1%`) | `0/30` (`328/34.3`, `6`, `96.2%`) | `18/90` / `298.9` / `20` |
| `DC + ModA + AC_dX` | `30/30` (`44.8%`) | `5/30` (`411/70.7`, **`5`**, `20`, `100.0%`) | `8/30` (`412/128.0`, **`3`**, `19`, `93.8%`) | `0/30` (`293/33.0`, `6`, `100.0%`) | `13/90` / `231.8` / **`14`** |
| `DC + ModA + AC + RLS_XY` | `30/30` (`44.8%`) | `6/30` (`412/84.8`, `10`, `14`, `98.1%`) | `9/30` (`412/143.4`, `3`, `18`, `98.6%`) | `1/30` (`411/39.9`, `7`, `99.7%`) | `16/90` / `268.1` / `20` |

- `[已验证]` 自动门控选中 **`R028 Final`（`DC + ModB`）**（[`selected_r028_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/selected_r028_final.json)）；`+AC`、`+AC_dX`（虽将总碰撞压至最低 `14/90`，但掉球增多导致满步降为 `13/90`）及 `+RLS_XY`（`16/90`）因 30 种子满步未优于 `19/90` 自动剔除。

---

## 4. 冻结代码 `8293d1b` 回归校验与正式十种子（`100–109`）验收

### 4.1 回归守卫（`8293d1b`）

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：exit 0，Phase 1/2/3 冒烟全过。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：exit 0，`Legacy matches R018: True`、`complete sensorless gate: True`。
- `[已验证]` `l1_showcase (legacy)` SHA-256 与 R018 逐比特一致（`True`）。
- `[已验证]` `l1_showcase (hardened)` 正式 10 种子（`100–109`）：`R028 DC Only`（`10/10` 满步、0 掉球、0 碰撞、411/411.0、`0/10` 越限、`41.5%` 腕峰）与 **`R028 Final`（`10/10` 满步、0 掉球、0 碰撞、409/409.0、`0/10` 越限、`43.6%` 腕峰）**均满分通过。

### 4.2 正式十种子（`100–109`）演进对比表

来源：`.\.venv\Scripts\python.exe -m experiments.r028_formal_accept`（[`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/formal_acceptance.md)、[`formal_acceptance.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/formal_acceptance.json)）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R025-SoftBase | **2/10** | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R026 Final | **2/10** | **30%** | 50% | 411 / **82.2** | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R027 FC-Only | 0/10 | 80% | **20%** | 56 / 10.2 | **96.0** | **1/10** | **89.5%** |
| `l2_mild` | R027 Final | 1/10 | 50% | 40% | **413** / 43.6 | 93.0 | **1/10** | **89.5%** |
| `l2_mild` | R028 DC Only | **2/10** | 40% | 40% | 411 / 82.1 | 75.0 | 2/10 | 96.3% |
| `l2_mild` | **R028 Final (`DC + ModB`)** | 0/10 | 90% | **20%** | 19 / 1.9 | 76.5 | 2/10 | 98.0% |
| `l3_vision_mild` | R025-SoftBase | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | **0/10** | 60.8% |
| `l3_vision_mild` | R026 Final | 0/10 | 20% | 80% | 348 / 34.8 | 81.5 | **0/10** | 60.8% |
| `l3_vision_mild` | R027 FC-Only | **3/10** | **10%** | 60% | **411 / 123.1** | 76.0 | **0/10** | **57.8%** |
| `l3_vision_mild` | R027 Final | 2/10 | 20% | 60% | 411 / 116.8 | 84.5 | **0/10** | 62.8% |
| `l3_vision_mild` | R028 DC Only | 1/10 | 60% | 30% | 410 / 41.0 | 87.5 | 2/10 | 86.6% |
| `l3_vision_mild` | **R028 Final (`DC + ModB`)** | 2/10 | 60% | **20%** | 410 / 81.8 | **97.0** | 1/10 | 76.6% |
| `l3_vision_moderate` | R025-SoftBase | 0/10 | 70% | **30%** | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| `l3_vision_moderate` | R026 Final | 0/10 | 70% | **30%** | 58 / 9.7 | **103.5** | 5/10 | 98.2% |
| `l3_vision_moderate` | R027 FC-Only | 0/10 | 70% | **30%** | 69 / 10.8 | 92.5 | 4/10 | 96.8% |
| `l3_vision_moderate` | R027 Final | 0/10 | **60%** | 40% | 39 / 6.2 | 89.5 | 6/10 | 98.7% |
| `l3_vision_moderate` | R028 DC Only | 0/10 | **60%** | 40% | 70 / 10.7 | 75.0 | 4/10 | **95.0%** |
| `l3_vision_moderate` | **R028 Final (`DC + ModB`)** | 0/10 | 70% | **30%** | **314 / 31.4** | 76.0 | **3/10** | 98.2% |
| `l2_moderate` | R025-SoftBase | 0/10 | **50%** | 50% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| `l2_moderate` | R026 Final | 0/10 | 60% | 40% | 0 / 0.0 | 49.5 | 3/10 | 94.2% |
| `l2_moderate` | R027 FC-Only | 0/10 | 80% | 20% | 0 / 0.0 | 56.5 | 5/10 | 95.0% |
| `l2_moderate` | R027 Final | 0/10 | 70% | 30% | 0 / 0.0 | 54.0 | 4/10 | 92.7% |
| `l2_moderate` | R028 DC Only | 0/10 | 90% | **10%** | 0 / 0.0 | 55.0 | 3/10 | 94.3% |
| `l2_moderate` | **R028 Final (`DC + ModB`)** | 0/10 | 90% | **10%** | 0 / 0.0 | **58.5** | **1/10** | **86.8%** |

### 4.3 30 种子开发集（`20–49`）vs 10 种子正式集（`100–109`）泛化对照

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R027 Final | **9/30 (30.0%)** | **413 / 125.2** | 10/30 | **92.6%** | 1/10 (10%) | **413** / 43.6 | 4/10 | **89.5%** |
| `l2_mild` | R028 DC Only | 6/30 (20.0%) | 411 / 83.4 | **8/30** | 95.3% | **2/10 (20%)** | 411 / **82.1** | 4/10 | 96.3% |
| `l2_mild` | **`R028 Final`** | 7/30 (23.3%) | 411 / 95.6 | 10/30 | 99.0% | 0/10 (0%) | 19 / 1.9 | **2/10** | 98.0% |
| `l3_vision_mild` | R027 FC-Only | 6/30 (20.0%) | 411 / 96.3 | 11/30 | 98.0% | **3/10 (30%)** | **411 / 123.1** | 6/10 | **57.8%** |
| `l3_vision_mild` | R027 Final | 7/30 (23.3%) | 413 / 127.5 | 10/30 | 96.2% | 2/10 (20%) | 411 / 116.8 | 6/10 | 62.8% |
| `l3_vision_mild` | R028 DC Only | 7/30 (23.3%) | 411 / 106.6 | **3/30** | **95.1%** | 1/10 (10%) | 410 / 41.0 | 3/10 | 86.6% |
| `l3_vision_mild` | **`R028 Final`** | **11/30 (36.7%)** | **411 / 166.9** | **3/30** | 96.0% | 2/10 (20%) | 410 / 81.8 | **2/10** | 76.6% |
| `l3_vision_moderate` | R027 Final | 0/30 (0.0%) | 194 / 8.9 | 16/30 | 97.5% | 0/10 (0%) | 39 / 6.2 | 4/10 | 98.7% |
| `l3_vision_moderate` | R028 DC Only | 0/30 (0.0%) | 82 / 9.2 | 7/30 | 96.5% | 0/10 (0%) | 70 / 10.7 | 4/10 | **95.0%** |
| `l3_vision_moderate` | **`R028 Final`** | **1/30 (3.3%)** | **410 / 34.8** | **6/30** | **96.2%** | 0/10 (0%) | **314 / 31.4** | **3/10** | 98.2% |

---

## 5. 结果分析与待决问题

1. `[已验证]` **深碗手指机制已被正面验证**：联合前馈重标定的 `DeepCradle` 将 2 号球 `ScoopArc` 微空飘从 `11.5–14.0 mm` 压至 `0.00–2.28 mm`，并把 `l3_vision_mild` 碰撞率在 `20–49` 压至 `3/30`（`10%`）、在 `100–109` 压至 `20%`（vs `R027 Final 60%`、`R026 80%`），同时使 `R028 Final` 在 `20–49` 首次于 `l3_vision_moderate` 跑出 `1/30` 满步并在 `100–109` 把净级联从 `39` 推至 `314` 步。
2. `[已验证]` **正式集分化与局限**：`R028 Final`（`DC + ModB`）在 `l2_mild` 正式集 `100–109` 跌至 `0/10`（`19/1.9`, `drop=90%`），而未开 `ModB` 的 `R028 DC Only` 在 `l2_mild 100–109` 仍保住 `2/10`（`82.1`）。原因在于 `ModB` 全局开启 `ref_filter_wn=34` 与 `wrist_lead_scale=0.72` 虽然抑制了视觉噪声下腕力与碰撞，却在无视觉帧跳变、偏重物理/手指漂移的 `l2_mild` 下引入跟踪相位滞后；此外在 `l3_vision_moderate` 个别长程接近关节限位的局中，腕峰仍偶触 `98.2%`（仅 `l2_moderate` 从 `92.7%` 压至 `86.8%`）。
3. **待决问题**：
   - 将 `ModB` 的手腕/参考低通与 `wrist_lead_scale=0.72` 与纯 `L2` 机械漂移解耦（仅在感知模式存在低频相机/估计跳跃时激活更强参考平滑，而在纯 `L2` 保留 `DC Only` 的快速响应与高 `l2_mild` 成功率，或由轻量事件学习联合补偿不同漂移方向）。
   - 对 `l3_vision_moderate` 少数接近手腕限位边缘的剧烈回拉做平滑限幅以消除剩余 `>85%` 尖峰。
   - 本轮未修改 `00_PROJECT.md` 与 `01_ARCHITECTURE.md`，无未报批架构变更。

---

## 6. PowerShell `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 验证退出码 0）

在仓库根目录 PowerShell 运行（每档先播 `R027 Final`，再播 `R028 Final`）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 1) l3_vision_mild 对比：R027 Final vs R028 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r028_deep_cradle_mod_filter\selected_r028_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 2) l3_vision_moderate 对比：R027 Final vs R028 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r028_deep_cradle_mod_filter\selected_r028_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 3) l2_mild 对比：R027 Final vs R028 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r028_deep_cradle_mod_filter\selected_r028_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
```
