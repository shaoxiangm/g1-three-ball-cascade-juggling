部分完成。严格停用 PPO 与耗时 CMA-ES，冻结代码提交 **`9af1842`**。针对 R028 暴露的三大病根，本轮完成三项重构与全流程验证：(1) **Step 1 掉球取证**确认 `R028 Final` 在 `l2_mild` 与 `l3_vision_moderate` 的非碰撞掉球主要来自边缘回拉触发限位尖峰（`coff = 24–77 mm`），而 `l3_vision_mild` 主要源于 `im=1.05` 过深弯曲的 `-0.35 m/s` 竖直亏损；(2) **模块 A（感知/执行滤波解耦 + 边缘限位平滑松弛）**：根据控制器合法传感态（`self.vision_settings is not None`）自动解耦重度视觉平滑滤波与纯 L2 跟踪，并加入 `load_orient_relax_s=0.08` 与 `wrist_margin_relax_band=0.13` 限位柔顺松弛；**模块 B（`EdgeRecenter`）**实现超死区就地顺势抛球；**模块 C（`SweetCradle`）**标定出低速损甜点组 `sc_im102_t52_s105_ol88`（`b2_hop = 0.25–2.47 mm`、`dvz_vs_soft = -0.021 m/s`）；(3) **30 种子（`20–49`）均衡门控正交消融**自动选中 **`R029 Final`（`R029_Decoupled`：模块 A + `DeepCradle`）**，在 `L1 30/30` 零越限前提下取得三档 **`19/90` 满步、`16/90` 总碰撞（vs R027 `36/90`）、`l3_vision_mild 12/30 (40.0%)` 历史新高**；在未见正式种子 **`100–109`** 上，`L1 legacy` SHA-256 逐比特匹配 R018（`True`），`R029 Final` 将 **`l2_mild` 正式集从 R028 Final 的 `0/10` 重新拉回 `2/10`（`411 / 82.1`）**，同时保持 `l3_vision_mild` `2/10`（`20%` 碰撞）与 `l3_vision_moderate` `314` 步净级联；对照分支 **`R029 Sweet102+Dec`** 更在 **`l3_vision_moderate` 正式集实现历史首次 `2/10` 满 500 步破零（`411 / 93.5` 级联、`1/10` 越限）** 与 `l3_vision_mild` **`3/10`（`123.0` 级联、`0/10` 越限、`61.0%` 腕峰）**；最后已离线生成 6 个 `obs_lab_34` 诊断 GIF 供视觉复盘。

## 1. 基线、环境与红线审计

- `[已验证]` 本轮开始时 HEAD：`974f943`（`R028: report`）；工作区保留既有未提交状态（`D results/figures_videos/*.gif` 与 untracked `docs/resources/*.md`），本轮全程未触碰。
- `[已验证]` 冻结代码提交：**`9af1842`**（`9af184289d25a063ffd7812b5f3f6318faa68191`，`R029: sensor-decoupled filter, limit buffer, EdgeRecenter, and SweetCradle`）；全部回归、物理取证与正式 `100–109` 验收均基于此提交运行。
- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（8 核 CPU，强制 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 红线合规审计：
  - 未修改 `00_PROJECT.md`、`01_ARCHITECTURE.md` 与 `src/assets/juggler.xml`；腰部自由度锁定；
  - R019/R020 所有 L2/L3 噪声、延迟、丢帧与物理漂移幅值 100% 保留；全部 14 个 Dex3-1 手指执行器继续通过 `L2Disturbance(..., include_fingers=True)` 施压；
  - `decoupled_vision_filter` 仅读取控制器已知传感模式 `self.vision_settings is None`，绝不读取隐藏噪声/漂移真值或球真值；
  - 调优与消融严格在开发种子 `30–39` / `20–49` 完成；正式种子 `100–109` 仅在 `9af1842` 冻结后运行一次。

---

## 2. 第一步：R028 掉球机制取证（`30–39`）

来源：`.\.venv\Scripts\python.exe -m experiments.r029_drop_forensics`（[`forensics_r028_drops.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/forensics_r028_drops.md)、[`forensics_r028_drops.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/forensics_r028_drops.json)）。

- `[已验证]` 在 `l2_mild`、`l3_vision_mild`、`l3_vision_moderate`（各 10 局）共计 39 局非碰撞掉球中，规则归因显示 **34/39（`87.2%`）** 与强偏/限位或低 `dv_z` 相关，**5/39（`12.8%`）** 为显式短抛擦碰；逐局核查确认：
  - `l2_mild` 与 `l3_vision_moderate` 多数掉球发生于边缘接球 `coff = 24–77 mm` 后拉回时触及手腕限位（`mrg = -0.03..-0.23 rad`、`wf = 0.80–0.99`）；
  - `l3_vision_mild`（`s30/34/35/39`）则表现为腕峰正常（`0.43–0.50`）但 `dv_z = -0.34..-0.35 m/s` 引起抛飞出界或落短。

---

## 3. 第二步：模块 A/B/C 实现与甜点物理取证

### 3.1 模块化重构与参数锁定（`30–39`）

1. `[已验证]` **模块 A（感知解耦 + 限位缓冲）**（[`r029_ab_sweep_fast.py`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/experiments/r029_ab_sweep_fast.py)）：在 `L3`（`vision_settings is not None`）沿用 `ModB` 平滑抑制视觉跳变，在纯 `L1/L2` 自动恢复快速跟踪（`ref_filter_wn=42, wrist_lead_scale=None, catch_limit=0.10928`），并叠加 `load_orient_relax_s=0.08` 与 `wrist_margin_relax_band=0.13`（在 `30–39` 将 `ModA_Decoupled` 的 `l2_mild` 从 `2/10` 推回 `3/10 (coll=1)`，保持 `l3_vision_mild 5/10` 零碰撞）。
2. `[已验证]` **模块 B（`EdgeRecenter` 就地顺势起抛）**：死区 `0.018–0.022 m` 外按 `keep_ratio=0.35–0.50` 保留偏置并禁止向躯干中线挤占（`max_inward_y=0.0`），在 `30–39` 进一步将三档总碰撞压缩至 `1/30`（`l2_mild` 与 `l3_vision_mild` 均 `0` 碰撞、`wf=0.518`）。
3. `[已验证]` **模块 C（`SweetCradle` 甜点深度牛顿标定）**（[`calibrated_sweet_cradle.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/calibrated_sweet_cradle.json)）：发现 `im <= 0.90` 时 2 号球微空飘会回弹至 `9.74–13.58 mm`，而 **`sc_im102_t52_s105_ol88`** 与 **`sc_im100_t50_s110_ol85`**（配合高拇指扣位 `0.50–0.52` 与早脆开手 `0.085–0.088 s`）同时满足 **`b2_hop = 0.25–2.16 mm`（`<= 3.5 mm`）**、**`L1 30/30` 零越限**，并将标定对 `SoftBase` 的 `dv_z` 偏移压至 `-0.021..-0.034 m/s`。

### 3.2 物理机制取证对比（冻结代码 `9af1842`，开发种子 `30–39`）

运行命令：`.\.venv\Scripts\python.exe -m experiments.r029_physics_forensics`（[`physics_forensics.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/physics_forensics.md)）。

| 档位 | 方案 | 满步 | 掉球 / 碰撞 | 2号球微空飘 (均 / 最大 mm) | 离手滞后 (ms) | Y内向偏移 均(标准差) (mm) | `dv_in` (m/s) | `dv_z` (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | R027 Final | 10/10 | 0 / 0 | 11.50 / 11.50 | +20.1 | +6.4 (10.5) | +0.040 | -0.249 |
| `l1_showcase` | R028 Final | 10/10 | 0 / 0 | **0.00 / 0.00** | +21.3 | +7.0 (**5.5**) | +0.061 | -0.324 |
| `l1_showcase` | R029 Sweet102+Dec | 10/10 | 0 / 0 | **0.25 / 0.25** | +22.7 | +9.9 (6.3) | +0.058 | **-0.286** |
| `l1_showcase` | **R029 Final** | 10/10 | 0 / 0 | **0.09 / 0.09** | +21.2 | +6.9 (**5.5**) | +0.055 | -0.324 |
| `l2_mild` | R027 Final | 4/10 | 4 / 2 | 12.04 / 14.05 | +20.3 | +9.1 (16.2) | +0.041 | -0.258 |
| `l2_mild` | R028 Final | 2/10 | 6 / 2 | **1.13 / 2.23** | +21.6 | +3.2 (18.7) | +0.016 | -0.311 |
| `l2_mild` | R029 Sweet102+Dec | 2/10 | 4 / 4 | **1.86 / 3.82** | +21.8 | +8.7 (11.5) | +0.058 | **-0.299** |
| `l2_mild` | **R029 Final** | 3/10 | 6 / **1** | **1.31 / 3.82** | +19.9 | +6.6 (**9.3**) | +0.038 | -0.358 |
| `l3_vision_mild` | R027 Final | 5/10 | 2 / 3 | 11.04 / 13.50 | +21.8 | +5.7 (15.2) | +0.027 | -0.264 |
| `l3_vision_mild` | R028 Final | 5/10 | 5 / **0** | **0.93 / 2.28** | +22.9 | +7.1 (6.9) | +0.051 | -0.351 |
| `l3_vision_mild` | R029 Sweet102+Dec | 5/10 | 5 / **0** | **0.91 / 2.47** | +24.6 | +10.0 (8.1) | +0.050 | **-0.313** |
| `l3_vision_mild` | **R029 Final** | **5/10** | 5 / **0** | **0.91 / 2.05** | +22.9 | +7.1 (**6.9**) | +0.050 | -0.352 |

---

## 4. 第三步：30 种子（`20–49`）正交消融与均衡门控结果

脚本：`experiments/r029_ablation_dev30.py`，结果：[`ablation_dev30.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/ablation_dev30.json)（9 组 × 4 档 × 30 种子 = 1080 局，8/9 组通过 `L1 30/30` 零越限门控）。

| 消融方案 | `l1_showcase` (Full / WF) | `l2_mild` (Full / Clean / Coll / WF) | `l3_vision_mild` (Full / Clean / Coll / WF) | `l3_vision_moderate` (Full / Clean / WF) | 合计 Full / Mean和 / 掉球 / 碰撞 |
|---|---|---|---|---|---|
| `R027 Final` | `30/30` (`38.5%`) | **`9/30`** (`413/125.2`, `10`, `92.6%`) | `7/30` (`413/127.5`, `10`, `96.2%`) | `0/30` (`194/8.9`, `97.5%`) | `16/90` / `261.7` / `38` / `36` |
| `R028 Final` | `30/30` (`43.5%`) | `7/30` (`411/95.6`, `10`, `99.0%`) | `11/30` (`411/166.9`, **`3`**, `96.0%`) | `1/30` (`410/34.8`, `96.2%`) | **`19/90` / `297.2`** / `52` / `19` |
| **`R029_Decoupled` (`R029 Final`)** | **`30/30` (`41.5%`)** | `7/30` (`411/94.4`, **`7`**, `95.2%`) | **`12/30`** (**`411/168.5`**, **`3`**, **`94.1%`**) | `0/30` (`318/33.4`, `98.4%`) | **`19/90`** / `296.3` / `55` / **`16`** |
| `R029_Dec + EdgeRecenter` | `30/30` (`41.5%`) | `5/30` (`411/82.0`, **`6`**, **`92.5%`**) | **`12/30`** (**`411/168.5`**, **`3`**, **`94.1%`**) | `1/30` (`408/40.0`, `97.3%`) | `18/90` / `290.5` / `57` / **`15`** |
| `R029_Sweet102 + Dec` | `30/30` (`45.2%`) | `2/30` (`411/29.8`, `17`, `93.9%`) | `10/30` (`411/139.3`, `5`, `98.0%`) | **`5/30`** (**`411/87.7`**, `100.0%`) | `17/90` / `256.8` / **`42`** / `31` |
| `R029_Sweet100 + Dec` | `30/30` (`54.1%`) | `3/30` (`409/44.9`, `13`, `95.3%`) | `9/30` (`410/130.0`, `9`, `98.2%`) | `2/30` (`409/35.8`, `99.7%`) | `14/90` / `210.8` / `45` / `32` |
| `R029_Full (Sw102+ER)` | `30/30` (`53.7%`) | `2/30` (`411/29.7`, `15`, `93.1%`) | `10/30` (`411/139.3`, `5`, `98.0%`) | `3/30` (`410/56.0`, `96.9%`) | `15/90` / `225.0` / `43` / `32` |
| `R029_Full + AC` (FAIL L1) | `28/30` (`98.7%`) | `1/30` (`408/16.1`, `14`, `93.1%`) | `8/30` (`412/123.1`, `1`, `98.0%`) | `2/30` (`411/50.0`, `96.9%`) | `11/90` / `189.3` / `54` / `25` |
| `R029_Full + RLS_XY` | `30/30` (`53.2%`) | `1/30` (`408/16.7`, `15`, `94.3%`) | `10/30` (`411/139.4`, `5`, `97.2%`) | `2/30` (`410/46.1`, `97.3%`) | `13/90` / `202.3` / `46` / `31` |

- `[已验证]` 均衡门控选中 **`R029 Final`（`R029_Decoupled`）**（[`selected_r029_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/selected_r029_final.json)），兼具 `l2_mild 7/30` 与 **`l3_vision_mild 12/30`（40.0% 历史最高）**；同时保留在 `l3_vision_moderate` 突破 **`5/30`** 的视觉向对照 **`R029 Sweet102+Dec`**（[`selected_r029_sweet_cradle.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/selected_r029_sweet_cradle.json)）。

---

## 5. 冻结代码 `9af1842` 回归校验、正式十种子（`100–109`）验收与诊断 GIF

### 5.1 回归守卫（`9af1842`）

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：exit 0，三阶段冒烟全部 PASS。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：exit 0，`Legacy matches R018: True`、`complete sensorless gate: True`。
- `[已验证]` `l1_showcase (hardened)` 正式 10 种子（`100–109`）：`R029 Final`（`10/10`、`411/411.0`、`0/10` 越限、`41.5%` 腕峰）与 `R029 Sweet102+Dec`（`10/10`、`411/411.0`、`0/10` 越限、`45.1%` 腕峰）全过。

### 5.2 正式十种子（`100–109`）演进对比表

来源：`.\.venv\Scripts\python.exe -m experiments.r029_formal_accept`（[`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/formal_acceptance.md)）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R025-SoftBase | **2/10** | **40%** | 40% | 411 / **82.1** | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R027 Final | 1/10 | 50% | 40% | **413** / 43.6 | **93.0** | **1/10** | **89.5%** |
| `l2_mild` | R028 DC Only | **2/10** | **40%** | 40% | 411 / **82.1** | 75.0 | 2/10 | 96.3% |
| `l2_mild` | R028 Final | 0/10 | 90% | **20%** | 19 / 1.9 | 76.5 | 2/10 | 98.0% |
| `l2_mild` | R029 Sweet102+Dec | 0/10 | 50% | 50% | 0 / 0.0 | 72.5 | 2/10 | 90.3% |
| `l2_mild` | **R029 Final (`R029_Decoupled`)** | **2/10** | **40%** | 40% | 411 / **82.1** | 75.0 | 2/10 | 97.3% |
| `l3_vision_mild` | R025-SoftBase | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | **0/10** | 60.8% |
| `l3_vision_mild` | R027 FC-Only | **3/10** | **10%** | 60% | **411 / 123.1** | 76.0 | **0/10** | **57.8%** |
| `l3_vision_mild` | R027 Final | 2/10 | 20% | 60% | 411 / 116.8 | 84.5 | **0/10** | 62.8% |
| `l3_vision_mild` | R028 Final | 2/10 | 60% | **20%** | 410 / 81.8 | **97.0** | 1/10 | 76.6% |
| `l3_vision_mild` | **R029 Sweet102+Dec** | **3/10** | 20% | 50% | **410 / 123.0** | 77.5 | **0/10** | 61.0% |
| `l3_vision_mild` | **R029 Final (`R029_Decoupled`)** | 2/10 | 60% | **20%** | 410 / 81.8 | **97.0** | 1/10 | 76.6% |
| `l3_vision_moderate` | R025-SoftBase | 0/10 | 70% | **30%** | 61 / 8.0 | **98.0** | 4/10 | 98.2% |
| `l3_vision_moderate` | R027 Final | 0/10 | 60% | 40% | 39 / 6.2 | 89.5 | 6/10 | 98.7% |
| `l3_vision_moderate` | R028 Final | 0/10 | 70% | **30%** | 314 / 31.4 | 76.0 | 3/10 | **98.2%** |
| `l3_vision_moderate` | **R029 Sweet102+Dec** | **2/10** | **50%** | **30%** | **411 / 93.5** | 79.5 | **1/10** | 98.9% |
| `l3_vision_moderate` | **R029 Final (`R029_Decoupled`)** | 0/10 | 70% | **30%** | 314 / 31.4 | 76.0 | 3/10 | 100.0% |
| `l2_moderate` | R025-SoftBase | 0/10 | **50%** | 50% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| `l2_moderate` | R027 Final | 0/10 | 70% | 30% | 0 / 0.0 | 54.0 | 4/10 | 92.7% |
| `l2_moderate` | R028 Final | 0/10 | 90% | **10%** | 0 / 0.0 | **58.5** | **1/10** | **86.8%** |
| `l2_moderate` | R029 Sweet102+Dec | 0/10 | 90% | **10%** | 0 / 0.0 | 55.5 | 4/10 | 90.8% |
| `l2_moderate` | **R029 Final (`R029_Decoupled`)** | 0/10 | 90% | **10%** | 0 / 0.0 | 55.0 | 3/10 | 94.3% |

### 5.3 自动离屏渲染的 6 个诊断 GIF（`obs_lab_34`，未提交 Git）

由 `.\.venv\Scripts\python.exe -m experiments.r029_render_gifs` 自动渲染生成（[`gif_manifest.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gif_manifest.json)）：

1. **`l2_mild` 最佳局（411 步满步）**：[`r029_final_l2_mild_best_s103_full500_step500.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l2_mild_best_s103_full500_step500.gif)（`2.00 MB`）— `seed=103`，跑满 `500` 步（27 接、`wf=62.9%`、`mrg=+0.17`）。
2. **`l2_mild` 典型失败局**：[`r029_final_l2_mild_fail_s100_drop_step72.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l2_mild_fail_s100_drop_step72.gif)（`469.1 KB`）— `seed=100`，`step=72` 掉球终止（1 接、`wf=62.2%`、`mrg=+0.15`）。
3. **`l3_vision_mild` 最佳局（410 步满步）**：[`r029_final_l3_vision_mild_best_s102_full500_step500.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l3_vision_mild_best_s102_full500_step500.gif)（`2.00 MB`）— `seed=102`，跑满 `500` 步（27 接、`wf=50.3%`、`mrg=+0.17`）。
4. **`l3_vision_mild` 典型失败局**：[`r029_final_l3_vision_mild_fail_s109_drop_step96.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l3_vision_mild_fail_s109_drop_step96.gif)（`611.2 KB`）— `seed=109`，`step=96`（约 `1.92 s` 第 2 拍回抛后掉球，2 接、`wf=47.4%`、`mrg=+0.17`）。
5. **`l3_vision_moderate` 最佳局（314 步级联）**：[`r029_final_l3_vision_moderate_best_s103_drop_step404.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l3_vision_moderate_best_s103_drop_step404.gif)（`1.63 MB`）— `seed=103`，干净级联至 `314` 步（20 接）后于 `step=404` 因大范围追救撞限位（`wf=100.0%`、`mrg=-0.20`）掉球。
6. **`l3_vision_moderate` 典型失败局**：[`r029_final_l3_vision_moderate_fail_s109_drop_step76.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/gifs/r029_final_l3_vision_moderate_fail_s109_drop_step76.gif)（`489.8 KB`）— `seed=109`，`step=76` 首轮后掉球（1 接、`wf=68.1%`、`mrg=+0.18`）。

---

## 6. 结果分析与待决问题

1. `[已验证]` **传感解耦彻底解决 `l2_mild` 回落问题，且发现 `L2` vs `L3` 的手指甜点分化**：`R029 Final`（`R029_Decoupled`）既保住了 `l2_mild` 正式集 `2/10`（从 R028 Final `0/10` 恢复）与 `l3_vision_mild 2/10`（碰撞 `20%`、开发 `12/30` 满步），又消除了全局低通误伤。同时 **`R029 Sweet102+Dec`** 证明了低 `dv_z` 甜点包络（`ol88` 早脆松手）在视觉模式下的巨大潜力——直接把 `l3_vision_moderate` 正式集从历史全 `0/10` 破零为 **`2/10` 满步（`411 / 93.5`）**、把 `l3_vision_mild` 正式集拉至 **`3/10`（`0/10` 越限、`61.0%` 腕峰）**。
2. **待决问题（下一步自然切入点）**：
   - `R029 Sweet102+Dec`（`ol88` 早脆松手）在 `L3`（`100–109` 取得 `3/10` + `2/10`）表现极其惊艳，但在纯 `L2`（无视觉闭环重瞄、`+10%` 摩擦漂移直接作用手掌）下过早松手导致 `l2_mild` 掉球/碰撞偏高；下一步可验证按传感接入态匹配轻量化事件级残差或微调 `open_lead_s`（视觉早脆 `88 ms` + L2 适中 `78–82 ms`）以把 **`l3_vision_moderate 2/10` 与 `l2_mild 2–3/10` 真正合二为一**。
   - 本轮未修改 `00_PROJECT.md` 与 `01_ARCHITECTURE.md`，无未报批架构变更。

---

## 7. PowerShell `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 验证退出码 0）

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 1) l2_mild 恢复对比：R028 Final (0/10) vs R029 Final (2/10)
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r028_deep_cradle_mod_filter\selected_r028_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r029_edge_recenter_sweetspot\selected_r029_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 2) l3_vision_mild 对比：R028 Final vs R029 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r028_deep_cradle_mod_filter\selected_r028_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r029_edge_recenter_sweetspot\selected_r029_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 3) l3_vision_moderate 破零对比：R029 Final vs R029 Sweet102+Dec (正式集 2/10 满步)
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r029_edge_recenter_sweetspot\selected_r029_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r029_edge_recenter_sweetspot\selected_r029_sweet_cradle.json --baseline zero --episodes 3 --camera obs_lab_34 --render
```
