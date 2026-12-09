部分完成。严格停用 PPO 与耗时 CMA-ES，以 `R025-SoftBase` / `R026 Final` 为干净起点，经第一步 XML 审计确认 `src/assets/juggler.xml` 已内置完整 14-DOF Dex3-1 手指位置伺服与碰撞体，无需改动 XML 即可保持 `L1 legacy` SHA-256 逐比特一致；并在 `src/controllers/realism.py` 中为手指执行器同等接入全套 L2 通信延迟抖动、力矩噪声/齿槽纹波、增益/阻尼/`tau` 随机化与编码器背隙/偏置。经 30 种子开发集（`20–49`）正交消融自动选中 **`R027 Final` (`r027_combo_clone_r026`：`FingerCradle` + `R026 dt+dT<=0` 防撞)**，在开发集将受扰满步推进至 **`16/90`**（`l2_mild 9/30`、`l3_vision_mild 7/30`，均净级联和 `261.7`），在正式未见种子 `100–109` 上将 `l3_vision_mild` 推进至 **`2/10` 满步（`411 / 116.8` 级联、`0/10` 越限、腕峰 `62.8%`）**，同场对比 **`R027 FingerCradle Only` (`r027_fc_clone`)** 更在 `l3_vision_mild` 正式集拿下 **`3/10` 满步（`411 / 123.1` 级联、掉球率降至 `10%`、`0/10` 越限、腕峰低至 `57.8%`）**，但 `l2_mild` 正式集为 `1/10`、`l2_moderate` / `l3_vision_moderate` 仍为 `0/10`，尚待进一步突破全档稳定恢复。

## 1. 基线、环境与红线审计

- `[已验证]` 本轮开始时 HEAD：`68305c6`（`R026: report`）；工作区保留既有未提交状态（`D results/figures_videos/*.gif` 与 `?? docs/resources/*.md`），本轮全程未触碰。
- `[已验证]` 正式冻结代码提交：**`4d8c406`**（`4d8c406634b67443e9b5e7b592cf7a81d40e6079`，`R027: Dex3-1 FingerCradle with L2 noise and ScoopStart dX ablation`）；全部回归、物理取证与正式验收均运行于干净提交 `4d8c406`。
- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（8 核 CPU，强制 `$env:OMP_NUM_THREADS='1'`、`$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 硬性红线合规：
  - 未修改 `00_PROJECT.md`、`01_ARCHITECTURE.md` 与 `src/assets/juggler.xml`；未解锁腰部自由度；
  - R019/R020 定义的所有 L2/L3 扰动参数 100% 保留；开启 `finger_cradle=True` 时通过 `L2Disturbance(..., include_fingers=True)` 对 14 个 Dex3-1 手指关节施加同等 L2 延迟、力矩噪声/齿槽、增益/阻尼/`tau` 漂移与编码器噪声；
  - 手指控制仅依赖本地二值触觉支持状态、控制器相位/名义时间与带噪合法距离，未偷读球体真值；
  - 全部扫参与正交消融严格在开发种子 `20–49` 完成；正式种子 `100–109` 仅在冻结提交 `4d8c406` 后运行一次。

---

## 2. 第一步：Dex3-1 模型与 L2 噪声合规审计

完整审计表见 [`dex3_audit.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/dex3_audit.md)。

1. `[已验证]` **模型拓扑**：`src/assets/juggler.xml` 已包含左右手各 7 个 Dex3-1 转动关节（`thumb_0/1/2`、`middle_0/1`、`index_0/1`）及 14 个 MuJoCo 位置伺服执行器（`forcerange=[-1.4, 1.4] Nm`、`dyn=[0.005, 0, 0]`、`dof_damping=0.035`、`armature=0.0002`），掌面与指腹胶囊（`r=10 mm`、`friction=[1.38, 0.022, 0.007]`）均为 `contype=2`。无需改动 XML。
2. `[已验证]` **几何发现**：球心静止于 `palm_center = [0, 0, 0]`（球半径 `33 mm`）；R023–R026 既有 `finger_pose("cradle")`（`amount=0.33`）下，`thumb_2_pad` 距球面 `17.3 mm`、`middle_1/index_1_pad` 距球面 `39.8 mm`（仅位于 `z=-22.2 mm` 下方）。
3. `[已验证]` **L2 合规补洞**：原 `realism.py`（`L2Disturbance`）仅扰动 14 个臂部驱动器。本轮新增 `include_fingers=True` 独立随机流分支，在启用 `finger_cradle` 时同等施加延迟队列、力矩等效扰动（`d_tau / max(kp, 0.5)`）、`tau_drift`、`dof_damping`、动态 `kp` 增益漂移（`G1Kinematics.fingers_custom`）及编码器偏置/背隙，同时保持 `include_fingers=False` 与历史 R018–R026 逐比特一致。

---

## 3. 第二/三步：三段式 `FingerCradle`、`_begin_scoop` 全段 `dX` 与物理机理取证

### 3.1 开发集调试与物理约束发现（`30–39`）

1. `[已验证]` **大弯曲角/高初刚度触发 L1 失稳根因**：初筛中将 `middle/index` 卷曲至 `0.45–0.88 rad` 或在 `LOAD` 初段用恒定高刚度（`kp=1.35–2.28`），会在 `t=0.03–0.10 s` 将 0 号球横向碰偏 `2.3 mm`，进而改变右侧开球自适应时机或导致 1 号球/2 号球在 `88 mm` 窄掌上碰撞/掉落；此外受位置伺服机械时间常数 `(kv + dof_damp) / kp` 限制，`kp=1.35` 在 `50 ms` 窗口内无法快速张合。
2. `[已验证]` **软渐变 `FingerCradle` 达标条件**：保持 `SoftBase` 经过验证的软起步刚度斜坡（`kp: 0.43 -> 2.28`、`kv: 0.050 -> 0.080`）与因果相位切换（`LOAD` 及 `THROW` 前半段维持浅碗、`release - 47 ms` 起平展撤离至 `0.00`、`RECOVER/CATCH` 张开至 `0.11`），`fc_clone` 与 `fc_im42_th34` 均无需额外前馈微调即可严格恢复 **`L1 10/10`（开发 30/30、`wf=38.5% / 43.6%`）**。
3. `[已验证]` **`_begin_scoop` 全段 `dX` 规划的时空解耦规律**：在 `_begin_scoop` 起点一步确定整条 `ScoopArc` 的 `dX + dt + dT<=0` 虽然在 `30–39` 上把 `l2_mild` 碰撞从 `4` 降至 `2`（`sc_dx_104`），但在 `L3` 上因对手球刚离手（`< 60 ms`）时卡尔曼速度方差尚大，造成 `l3_vision_mild` 误触发掉球（`5/10` drops、`2/10` full）；即便拆分两阶段（仅允许 `age >= 0.06 s` 球触发起点 `dX`，抛前再做 `dt + dT<=0`），30 种子下全段 `dX` 仍因偏向 `scoop_low` 拉低 `l3_vision_mild` 成功率，但成功将 30 种子碰撞进一步压至最低的 **`30/90`**（`r027_combo_clone_sc2st`，vs `SoftBase 40/90`）。

### 3.2 开启 `FingerCradle` 前后的物理机制取证（`30–39`）

来源：`.\.venv\Scripts\python.exe -m experiments.r027_physics_forensics`（[`physics_forensics.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/physics_forensics.md)）。

| 档位 | 方案 | 满步 | 掉球 / 碰撞 | 2号球微空飘 (均/最大 mm) | 离手滞后 (ms) | Y内向偏移 (mm) | `dv_in` (m/s) | `dv_z` (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | R025-SoftBase | 10/10 | 0 / 0 | 11.5 / 11.5 | +20.3 | +6.8 ± 9.7 | +0.045 | -0.268 |
| `l1_showcase` | R026 Final | 10/10 | 0 / 0 | 11.5 / 11.5 | +20.2 | +6.6 ± 9.7 | +0.041 | -0.260 |
| `l1_showcase` | R027 FC-Only (`fc_clone`) | 10/10 | 0 / 0 | 11.5 / 11.5 | +20.4 | +7.0 ± 10.4 | +0.047 | -0.269 |
| `l1_showcase` | **R027 Final** | 10/10 | 0 / 0 | 11.5 / 11.5 | +20.1 | +6.4 ± 10.5 | +0.040 | -0.249 |
| `l2_mild` | R025-SoftBase | 3/10 | 3 / 4 | 11.4 / 13.1 | +20.8 | +8.8 ± 17.3 | +0.044 | -0.255 |
| `l2_mild` | R026 Final | 4/10 | 2 / 4 | 11.4 / 13.1 | +20.5 | +8.0 ± 15.1 | +0.042 | -0.238 |
| `l2_mild` | R027 FC-Only (`fc_clone`) | 4/10 | 5 / **1** | 12.0 / 14.0 | +20.5 | +9.3 ± 15.8 | +0.044 | -0.259 |
| `l2_mild` | **R027 Final** | 4/10 | 4 / **2** | 12.0 / 14.0 | +20.3 | +9.1 ± 16.2 | +0.041 | -0.258 |
| `l3_vision_mild` | R025-SoftBase | 3/10 | 4 / 3 | 11.2 / 12.8 | +21.8 | +7.2 ± 16.9 | +0.053 | -0.301 |
| `l3_vision_mild` | R026 Final | 4/10 | 3 / 3 | 11.2 / 12.8 | +21.5 | +6.3 ± 14.8 | +0.038 | -0.273 |
| `l3_vision_mild` | R027 FC-Only (`fc_clone`) | 3/10 | 4 / 3 | 11.0 / 13.5 | +22.2 | +5.6 ± 19.9 | **+0.024** | -0.285 |
| `l3_vision_mild` | **R027 Final** | **5/10** | **2** / 3 | 11.0 / 13.5 | +21.8 | +5.7 ± 15.2 | **+0.027** | **-0.264** |

- `[已验证]` 真实机理核实（如实报告，不夸大）：在满足 `L1 30/30` 零碰撞的温和弯曲角（`0.33 rad`）下，`middle/index` 尚在球赤道以下（`-22 mm`），未能物理按低 2 号球 `11–12 mm` 微空飘（`11.0–12.0 mm` vs `11.2–11.5 mm`）；真正带来增益的是触觉-相位同步的 `_command_fingers` 状态机与协同 `dt+dT<=0` 防撞，将 `l3_vision_mild` 横向滑移偏差 `dv_in` 从 `+0.053` 压低至 **`+0.024..+0.027 m/s`**、`l2_mild` 碰撞率（`30–39`）由 `4/10` 降至 `1–2/10`。

---

## 4. 第四步：30 种子（`20–49`）正交消融全量对比

脚本：`experiments/r027_ablation_dev30.py`，结果：[`ablation_dev30_20_49.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/ablation_dev30_20_49.json)（11 组 × 4 档 × 30 种子 = 1320 局，全组通过 `l1_showcase 30/30` 零越限）。

| 消融方案 | `l1_showcase` (Full / WF max / Trig) | `l2_mild` (Full / Clean / Coll / Drop / WF) | `l3_vision_mild` (Full / Clean / Coll / Drop / WF) | `l3_vision_moderate` (Full / Clean / Coll / WF) | 30 种子扰动合计 Full & Mean 和 |
|---|---|---|---|---|---|
| `r027_softbase` | `30/30` (`38.7%`, `0.0`) | `4/30` (`411/64.6`, `10`, `16`, `94.6%`) | `5/30` (`411/80.9`, `14`, `11`, `93.5%`) | `0/30` (`179/14.3`, `16`, `96.8%`) | `9/90` / `159.8` |
| `r027_r026_final` | `30/30` (`38.7%`, `2.0`) | `8/30` (`414/123.9`, `11`, `11`, `94.6%`) | `5/30` (`413/76.9`, `15`, `10`, `94.6%`) | `0/30` (`239/20.0`, `13`, `97.7%`) | `13/90` / `220.8` |
| `r027_fc_clone` (`FC Only`) | `30/30` (`38.5%`, `0.0`) | `7/30` (`411/107.4`, `8`, `15`, `92.6%`) | `6/30` (`411/96.3`, `11`, `13`, `98.0%`) | `0/30` (`194/12.2`, `14`, `96.7%`) | `13/90` / `215.8` |
| `r027_fc_im42` (`FC im=0.42`) | `30/30` (`43.6%`, `0.0`) | `6/30` (`411/76.1`, `9`, `15`, `97.1%`) | `5/30` (`411/71.5`, `15`, `10`, `89.6%`) | `0/30` (`138/13.9`, `14`, `96.4%`) | `11/90` / `161.4` |
| `r027_sc_dx_only` (`ScoopStart`) | `30/30` (`38.7%`, `0.0`) | `4/30` (`413/56.1`, `10`, `16`, `94.6%`) | `2/30` (`411/52.9`, `9`, `19`, `94.1%`) | `0/30` (`214/15.1`, `14`, `96.8%`) | `6/90` / `124.1` |
| `r027_sc_two_stage` | `30/30` (`38.9%`, `2.6`) | `5/30` (`413/74.6`, `11`, `14`, `94.6%`) | `4/30` (`413/63.7`, `12`, `14`, `95.8%`) | `0/30` (`45/4.4`, `14`, `97.7%`) | `9/90` / `142.8` |
| **`r027_combo_clone_r026` (`R027 Final`)** | **`30/30` (`38.5%`, `5.0`)** | **`9/30` (`413/125.2`, `10`, `11`, `92.6%`)** | **`7/30` (`413/127.5`, `10`, `13`, `96.2%`)** | `0/30` (`194/8.9`, `16`, `97.5%`) | **`16/90` / `261.7`** |
| `r027_combo_clone_sc2st` | `30/30` (`38.9%`, `5.2`) | `8/30` (`412/112.2`, **`7`**, `15`, `92.6%`) | `5/30` (`413/88.1`, **`10`**, `15`, `96.6%`) | `0/30` (`194/11.0`, **`13`**, `97.5%`) | `13/90` / `211.2` |
| `r027_combo_im42_r026` | `30/30` (`43.6%`, `4.0`) | `7/30` (`413/99.3`, `11`, `12`, `97.1%`) | **`7/30`** (`413/97.5`, `13`, `10`, `97.0%`) | `0/30` (**`378/20.7`**, `15`, `97.9%`) | `14/90` / `217.5` |
| `r027_combo_im42_sc2st` | `30/30` (`43.6%`, `4.0`) | `6/30` (`413/86.7`, `11`, `13`, `97.1%`) | `3/30` (`413/53.2`, `14`, `13`, `97.0%`) | `0/30` (`84/7.6`, `15`, `97.9%`) | `9/90` / `147.5` |
| `r027_combo_rls_xy` (`+RLS XY`) | `30/30` (`37.8%`, `4.2`) | `6/30` (`412/91.1`, **`7`**, `17`, `92.9%`) | `2/30` (`413/56.1`, `12`, `16`, `96.6%`) | **`1/30`** (**`404/15.8`**, `16`, `97.1%`) | `9/90` / `163.0` |

- `[已验证]` 自动门控选中 **`R027 Final` (`r027_combo_clone_r026`)**（[`selected_r027_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/selected_r027_final.json)）与纯手指对照 **`R027 FC-Only` (`r027_fc_clone`)**（[`selected_r027_fc_only.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/selected_r027_fc_only.json)）；`r027_combo_rls_xy`（`9/90`）因明显低于 `16/90` 被自动剔除。

---

## 5. 冻结代码 `4d8c406` 回归校验与正式十种子（`100–109`）验收

### 5.1 回归守卫（`4d8c406`）

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：exit 0，三阶段冒烟全部 PASS。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：exit 0，`Legacy matches R018: True`、`complete sensorless gate: True`。
- `[已验证]` `l1_showcase (legacy)` SHA-256 与 R018 逐比特一致（`True`）。
- `[已验证]` `l1_showcase (hardened)` 正式 10 种子（`100–109`）：`R027 FC-Only` 与 `R027 Final` 均 **`10/10` 满步**、0 掉球、0 碰撞、411 / 411.0 级联、**`0/10` 越限**、腕峰 **`38.5%`**。

### 5.2 正式十种子（`100–109`）全量演进对比表

来源：`.\.venv\Scripts\python.exe -m experiments.r027_formal_accept`（[`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/formal_acceptance.md)、[`formal_acceptance.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/formal_acceptance.json)）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| `l2_mild` | R025-SoftBase | **2/10** | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R026 Final | **2/10** | **30%** | 50% | 411 / **82.2** | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R027 FC-Only (`r027_fc_clone`) | 0/10 | 80% | **20%** | 56 / 10.2 | 96.0 | **1/10** | **89.5%** |
| `l2_mild` | **R027 Final (`r027_combo_clone_r026`)** | 1/10 | 50% | 40% | **413** / 43.6 | 93.0 | **1/10** | **89.5%** |
| `l3_vision_mild` | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| `l3_vision_mild` | R025-SoftBase | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | **0/10** | 60.8% |
| `l3_vision_mild` | R026 Final | 0/10 | 20% | 80% | 348 / 34.8 | 81.5 | **0/10** | 60.8% |
| `l3_vision_mild` | R027 FC-Only (`r027_fc_clone`) | **3/10** | **10%** | **60%** | **411 / 123.1** | 76.0 | **0/10** | **57.8%** |
| `l3_vision_mild` | **R027 Final (`r027_combo_clone_r026`)** | **2/10** | 20% | **60%** | **411 / 116.8** | **84.5** | **0/10** | 62.8% |
| `l3_vision_moderate` | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| `l3_vision_moderate` | R025-SoftBase | 0/10 | 70% | 30% | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| `l3_vision_moderate` | R026 Final | 0/10 | 70% | 30% | 58 / 9.7 | **103.5** | 5/10 | 98.2% |
| `l3_vision_moderate` | R027 FC-Only (`r027_fc_clone`) | 0/10 | 70% | 30% | **69 / 10.8** | 92.5 | 4/10 | **96.8%** |
| `l3_vision_moderate` | **R027 Final (`r027_combo_clone_r026`)** | 0/10 | **60%** | 40% | 39 / 6.2 | 89.5 | 6/10 | 98.7% |
| `l2_moderate` | R024 `dwell24_open` | 0/10 | **40%** | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| `l2_moderate` | R025-SoftBase | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | **91.2%** |
| `l2_moderate` | R026 Final | 0/10 | 60% | 40% | 0 / 0.0 | 49.5 | 3/10 | 94.2% |
| `l2_moderate` | R027 FC-Only (`r027_fc_clone`) | 0/10 | 80% | **20%** | 0 / 0.0 | **56.5** | 5/10 | 95.0% |
| `l2_moderate` | **R027 Final (`r027_combo_clone_r026`)** | 0/10 | 70% | 30% | 0 / 0.0 | 54.0 | 4/10 | 92.7% |

### 5.3 30 种子开发集（`20–49`）vs 10 种子正式集（`100–109`）泛化对照

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R025-SoftBase | 4/30 (13.3%) | 411 / 64.6 | 10/30 | 94.6% | 2/10 (20%) | 411 / 82.1 | 4/10 | 92.3% |
| `l2_mild` | R026 Final | 8/30 (26.7%) | 414 / 123.9 | 11/30 | 94.6% | 2/10 (20%) | 411 / 82.2 | 5/10 | 92.3% |
| `l2_mild` | R027 FC-Only | 7/30 (23.3%) | 411 / 107.4 | **8/30** | 92.6% | 0/10 (0%) | 56 / 10.2 | **2/10** | **89.5%** |
| `l2_mild` | **`R027 Final`** | **9/30 (30.0%)** | **413 / 125.2** | 10/30 | 92.6% | 1/10 (10%) | **413 / 43.6** | 4/10 | **89.5%** |
| `l3_vision_mild` | R025-SoftBase | 5/30 (16.7%) | 411 / 80.9 | 14/30 | 93.5% | 1/10 (10%) | 411 / 47.9 | 7/10 | 60.8% |
| `l3_vision_mild` | R026 Final | 5/30 (16.7%) | 413 / 76.9 | 15/30 | 94.6% | 0/10 (0%) | 348 / 34.8 | 8/10 | 60.8% |
| `l3_vision_mild` | R027 FC-Only | 6/30 (20.0%) | 411 / 96.3 | 11/30 | 98.0% | **3/10 (30%)** | **411 / 123.1** | **6/10** | **57.8%** |
| `l3_vision_mild` | **`R027 Final`** | **7/30 (23.3%)** | **413 / 127.5** | **10/30** | 96.2% | **2/10 (20%)** | **411 / 116.8** | **6/10** | 62.8% |
| `l3_vision_moderate` | R025-SoftBase | 0/30 (0.0%) | 179 / 14.3 | 16/30 | 96.8% | 0/10 (0%) | 61 / 8.0 | 3/10 | 98.2% |
| `l3_vision_moderate` | R026 Final | 0/30 (0.0%) | **239 / 20.0** | **13/30** | 97.7% | 0/10 (0%) | 58 / 9.7 | 3/10 | 98.2% |
| `l3_vision_moderate` | R027 FC-Only | 0/30 (0.0%) | 194 / 12.2 | 14/30 | 96.7% | 0/10 (0%) | **69 / 10.8** | 3/10 | **96.8%** |
| `l3_vision_moderate` | **`R027 Final`** | 0/30 (0.0%) | 194 / 8.9 | 16/30 | 97.5% | 0/10 (0%) | 39 / 6.2 | 4/10 | 98.7% |

---

## 6. 结果分析与待决问题

1. `[已验证]` **`R027 Final` 与 `R027 FC-Only` 的实质突破与权衡**：在最受视觉噪声与滞后主导的 **`l3_vision_mild`** 上，`R027 Final` 将开发 30 种子推进至 **`7/30`（`127.5` 均净级联）**、正式 10 种子推进至 **`2/10`（`411 / 116.8` 级联、`0/10` 越限、腕峰 `62.8%`）**，而 `R027 FC-Only` 更在正式集突破至 **`3/10`（`123.1` 级联、掉球率仅 `10%`、腕峰低至 `57.8%`）**。但在纳入完整 L2 手指噪声后，`l2_mild` 正式集由 `2/10`（R025/R026）微降至 `1/10`（尽管越限由 `4/10` 降至 `1/10`、腕峰由 `92.3%` 降至 `89.5%`）。
2. **待决问题（后续方向）**：
   - 当前 Dex3-1 手指仅靠 `amount=0.33` 时 `middle/index` 尚低于球心 `-22 mm`，且若直接加大至 `0.55–0.85` 会与原有基于平掌滑移标定的 `R023_FEEDFORWARD` 发生冲突；下一步若要真正实现 2 号球 `0–3 mm` 零空飘，需将 `middle/index` 高位包络（`0.65–0.85`）与 **`finger_opening_dv` / `finger_return_dv` 整套起抛标定参数协同联合标定**，而非单改弯曲角。
   - 本轮未修改 `00_PROJECT.md` 与 `01_ARCHITECTURE.md`，无未报批架构变更。

---

## 7. PowerShell `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 验证退出码 0）

在仓库根目录 PowerShell 运行（每档先播 `R026 Final`，再播 `R027 Final`）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 1) l2_mild 对比：R026 Final vs R027 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 2) l3_vision_mild 对比：R026 Final vs R027 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 3) l3_vision_moderate 对比：R026 Final vs R027 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r027_dex3_cradle_scoop_dx\selected_r027_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
```
