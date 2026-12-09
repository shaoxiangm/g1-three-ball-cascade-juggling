部分完成。严格停用 PPO 与耗时 CMA-ES，以 `R025-SoftBase` 为唯一干净起点，在保持 `L1 legacy` 与 R018 SHA-256 逐比特一致、`L1 hardened` 30/30 与 10/10 满 500 步零越限（腕峰 `38.7%`）前提下，于 30 种子开发集（`20–49`）正交消融中自动筛出 **`R026 Final` (`r026_ac_dt_dT_ret165`)**（仅启用基于有效分离模型的 `dt_release + dT<=0` 弹道防撞预演器，剔除在 30 种子上未产生净收益的 `RelayCatch`、`3-axis dX` 与 `Gentle_RLS`）：其在开发集 `20–49` 将 `l2_mild` 满步翻倍至 **`8/30`（`26.7%`，平均无碰撞级联 `64.6 -> 123.9` 步）**，并在正式未见种子 `100–109` 上保持 `l2_mild` `2/10` 满步（`411 / 82.2` 级联、掉球率从 `40%` 降至 `30%`）、`l3_vision_mild` `0/10` 越限与 `60.8%` 腕峰（但 `l3_vision_mild` 正式集 `0/10` 满步、`80%` 碰撞），尚未达成全档稳定恢复。

## 1. 基线、环境与红线审计

- `[已验证]` 本轮开始时 HEAD：`65fb821`（`65fb82140d9e653b69bdeb430b301bbd716c8691`，`R025: report`）。开始时工作区已存在历史未提交状态：`D results/figures_videos/*.gif`（4 个早先已删除的 gif 跟踪记录）与 `?? docs/resources/*.md`（2 个用户资料文件），本轮全程未改动上述文件。
- `[已验证]` 正式冻结代码提交：**`f5bb35a`**（`f5bb35a26f1efb78728f2f6d24a3452667d0d941`，`R026: ballistic anti-collision previewer and relay catch ablation`）；全部回归、正式十种子（`100–109`）验收与 CLI 回放验证均运行于干净的 `f5bb35a` 工作区。
- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（8 核 CPU，并行与验收强制设置 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 硬性红线合规：
  - 未修改 `docs/ai/00_PROJECT.md` 与 `docs/ai/01_ARCHITECTURE.md`，未解锁腰部自由度；
  - R019/R020 定义的 `l2_mild`、`l2_moderate`、`l3_vision_mild`、`l3_vision_moderate` 所有扰动参数 100% 保留；
  - L3 仅使用卡尔曼估计与合法本地触觉/编码器（`anticoll` 在 `Flight` 仅记录控制器自身发出的 `release_time + planned_flight_time` 名义到达时间，未向对侧手偷传球体真实状态）；L2 未读取隐藏漂移参数；
  - 全部诊断、初筛（`30–39`）与 30 种子正交消融选优严格限定在独立开发集 `20–49`；正式种子 `100–109` 仅在代码提交 `f5bb35a` 冻结后运行一次。

---

## 2. 起点 `R025-SoftBase` 碰撞与掉球取证（`20–49`，90 局）

脚本：`experiments/r026_forensics_softbase.py`，完整报告：[`forensics_softbase.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/forensics_softbase.md)。

1. `[已验证]` **空中碰撞模式（35/90 局死于碰撞）**：
   - `l2_mild`（30 局：`5` 满步 / `7` 碰撞 / `18` 掉球）：`7/7 (100%)` 为 `rising_vs_falling`（刚抛起 `mean age = 0.079 s` 撞上对侧下落球），集中于第 `≤ 4` 拍（pair `'1-2': 4, '0-1': 3`），交错分量 `mean |dx, dy, dz| = [34.2, 29.1, 44.3] mm`；
   - `l3_vision_mild`（30 局：`5` 满步 / `16` 碰撞 / `9` 掉球）：`16/16 (100%)` 为 `rising_vs_falling`（`mean age = 0.104 s`，第 `≤ 4` 拍 13 次、第 `5–8` 拍 3 次；pair `'1-2': 6, '0-2': 6, '0-1': 4`），典型发生在 `t = 0.76s` (`0-1`)、`1.16s` (`1-2`)、`1.51s` (`0-2`)；
   - `l3_vision_moderate`（30 局：`0` 满步 / `12` 碰撞 / `18` 掉球）：`11/12` 为 `rising_vs_falling`、`1/12` 为 `both_rising`。
2. `[已验证]` **残余掉球模式（45/90 局死于掉球）**：
   - `44/45` 归类为 `out_of_workspace_missed_palm`，仅 `1/45` 为 `post_touch_bounce_or_rim_roll`（`l3_vision_mild`）；其中 `l2_mild` 的 `13/18`、`l3_vision_mild` 的 `6/9`、`l3_vision_moderate` 的 `9/18` 掉球集中发生在 **2 号球（feeder 来球）被接住后的首次回抛（第 5 拍）**。
   - 对失败与成功回放对比表明：在 `ScoopArc` 高侧向减速段（`-1.77 m/s`），2 号球会在掌内产生 ~`12 mm` 微空飘再落回指根斜坡，`±4 ms` 相位微偏即可令实际离手横向速度从 `+0.16` 偏移至 `-0.83 m/s`；同时在 `l3_vision_mild seed=30` 等首拍碰撞中，1 号球实际分离比名义 `release_time` 滞后 **`+22–24 ms`**、位置外偏 `39 mm` 且带 `dv_true ≈ [0, -0.25, -0.34] m/s` 滑移损失。

---

## 3. 阶段二/三模块设计与开发集筛选（`30–39` → `20–49`）

### 3.1 每拍抛前“弹道防撞预演器”（`CascadeController._plan_anticollision`）

- `[已验证]` 在 `src/controllers/cascade_controller.py` 中模块化实现，于每手 `LOAD` 阶段 `throw.start - anticoll_lead_s` 处仅评估一次，先计算对所有在飞合法估计球体的最小中心距，满足安全死区 `d_nom >= anticoll_safe_trigger_m` 时直接零改动返回，保护 `L1` 稳态节奏；
- `[已验证]` 快速扫参（`experiments/r026_stage23_sweep.py`，`30–39`）揭示三项关键物理规律：
  1. **严禁允许 `dT_flight > 0`**：当对面来球下落时，抛高加速上升会一头撞进下落球（`ac_dt_dT_106` 在 `l2_mild seed=31` 选择 `T: 0.670 -> 0.695` 后导致 `1.152 s` 正面相撞）；仅允许 `dT_flight <= 0`（`-0.075 .. 0.0 s`）从下方安全穿过；
  2. **必须建模实际有效离手滞后与滑移（`anticoll_use_eff_model=True`）**：纯理想 `v_launch` 会高估净距至 `0.131 m` 而漏报即将发生的碰撞（如 `l3_vision_mild seed=30`），同时计入 `(t_rel + 0.022, v_launch + [0, -0.18, -0.34])` 后在 `30–39` 上将 `l3_vision_mild` 推至 `4–5/10` 满步、腕峰压至 `0.660–0.686`；
  3. **`dY_inward` 与中程改 `scoop_low` 的 `dX` 会损伤窄掌稳定性**：即使平滑重规划 `ScoopArc` 五次多项式，`dY_inward` 仍令 `L1` 跌至 `7/10`（`wf=0.718`），而 `3-axis dX` 虽能把 30 种子合计碰撞从 `40/90` 降至 `32/90`（`-20%`），却因中段偏移掌低点推高侧向掉球率（`drops=51` vs `38`）。

### 3.2 短行程“接力赛式速度匹配接球”（`RelayCatch`）

- `[已验证]` 在 `_target` 与 `command` 中实现可配置开关 `relay_catch`、`relay_pre_lift`、`relay_extra_sink`、`relay_vm_gain_z`、`relay_cond_xy_m / relay_cond_eta_s` 与触觉后柔顺 `relay_post_soft_alpha`；
- `[已验证]` `30–39` 诊断表明：`relay_post_soft_alpha > 0`（触球后降刚度 `soft_alpha`）会破坏 `L1` 时序（`3/10`），明显 `pre_lift` 与无条件向下前馈 `vz` 会将 100 Hz 视觉 `eta` 跳变放大为手腕高频抖动（`l1_showcase` `0/10` 或 `l3_vision_mild` `wf` 升至 `0.95–0.97`）；仅采用条件门控且无 `soft_alpha` 的温和变体（`r026_rc_cond` / `rc_subtle`）能保持 `L1 30/30` 与低腕峰。

### 3.3 30 种子（`20–49`）正交消融全量对比

脚本：`experiments/r026_ablation_dev30.py`，结果：[`ablation_dev30_20_49.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/ablation_dev30_20_49.json)（每组每档 30 局，按“总满步 → 平均无碰撞级联和 → 碰撞/越限数”择优）。

| 消融方案 | `l1_showcase` (Full / WF max / Trig) | `l2_mild` (Full / Clean Max-Mean / Coll / Drop / WF) | `l3_vision_mild` (Full / Clean / Coll / Drop / WF) | `l3_vision_moderate` (Full / Clean / Coll / WF) | 30 种子扰动档合计 Full & Mean 和 |
|---|---|---|---|---|---|
| `r026_softbase` | `30/30` (`38.7%`, `0.0`) | `4/30` (`411/64.6`, `10`, `16`, `94.6%`) | `5/30` (`411/80.9`, `14`, `11`, `93.5%`) | `0/30` (`179/14.3`, `16`, `96.8%`) | `9/90` / `159.8` |
| `r026_ac_time_only` | `30/30` (`38.7%`, `0.3`) | `4/30` (`411/64.6`, `9`, `17`, `94.6%`) | `6/30` (`411/83.3`, `13`, `11`, `95.2%`) | `0/30` (`253/18.8`, `15`, `83.5%`) | `10/90` / `166.7` |
| `r026_ac_dt_dT_104` | `30/30` (`38.7%`, **`0.0`**) | `6/30` (`413/99.6`, `12`, `12`, `94.6%`) | **`6/30`** (`413/93.6`, `14`, `10`, `96.2%`) | `0/30` (`174/12.9`, `15`, `98.1%`) | `12/90` / `206.0` |
| **`r026_ac_dt_dT_ret165` (`R026 Final`)** | **`30/30` (`38.7%`, `2.0`)** | **`8/30` (`414/123.9`, `11`, `11`, `94.6%`)** | `5/30` (`413/76.9`, `15`, **`10`**, `94.6%`) | `0/30` (**`239/20.0`**, **`13`**, `97.7%`) | **`13/90` / `220.8`** |
| `r026_ac_3ax_sm` (`dt+dT+dX`) | `30/30` (`38.7%`, `0.0`) | `4/30` (`411/55.6`, **`9`**, `17`, `94.6%`) | `3/30` (`414/42.8`, **`9`**, `18`, `95.2%`) | `0/30` (`248/19.8`, `14`, `99.3%`) | `7/90` / `118.2` |
| `r026_rc_cond`（仅 RelayCatch） | `30/30` (`38.7%`, `0.0`) | `3/30` (`411/51.6`, `12`, `15`, `95.2%`) | `4/30` (`411/87.6`, `16`, `10`, `96.4%`) | `0/30` (`243/23.3`, `13`, `96.9%`) | `7/90` / `162.5` |
| `r026_ac_rc` (`AC + RC`) | `30/30` (`38.8%`, `5.0`) | `7/30` (`414/107.3`, `12`, `11`, `94.7%`) | `3/30` (`414/98.6`, `15`, `12`, `96.0%`) | `0/30` (`205/11.3`, `15`, `98.2%`) | `10/90` / `217.2` |
| `r026_ac_rc_rls` (`AC+RC+RLS`) | `30/30` (`45.2%`, `4.0`) | `4/30` (`413/63.6`, `9`, `17`, `96.5%`) | `1/30` (`411/43.0`, `18`, `11`, `92.8%`) | `0/30` (`89/7.8`, `14`, `100.0%`) | `5/90` / `114.4` |
| `r026_ac_rls` (`AC+RLS`) | `18/30` (未过 L1 门控) | `5/30` (`413/79.9`, `8`, `17`, `96.8%`) | `3/30` (`411/83.6`, `13`, `14`, `98.8%`) | `0/30` (`57/4.0`, `16`, `98.0%`) | 淘汰（破坏 L1） |

- `[已验证]` **30 种子自动淘汰结论**：
  - `RelayCatch`（`r026_rc_cond` `7/90`，`r026_ac_rc` `10/90`）与 `Gentle_RLS`（`r026_ac_rls` 破 L1，`r026_ac_rc_rls` `5/90`；原因之一是防撞修改 `dT` 与 `L1` 起抛微扰叠加触发了不必要的飞行时长 RLS 补偿）均未在 30 种子上带来净正收益，按规定全部自动剔除；
  - 最终选中配置 **`R026 Final` (`r026_ac_dt_dT_ret165`)** 落盘至 [`selected_r026_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/selected_r026_final.json)（与 `selected_r026_anticoll_only.json` 同为该最优配置）。

---

## 4. 冻结代码 `f5bb35a` 回归验证与正式十种子（`100–109`）验收

### 4.1 回归验证（`f5bb35a`）

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：exit 0，三阶段冒烟、物理接触与边界检查全部 PASS。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：exit 0，`Legacy matches R018: True`、`complete sensorless gate: True`（100–109 均满 `10.000s`，首 1.5s 最小球心距 `>= 0.12034 m`）。
- `[已验证]` `l1_showcase (legacy)` 与 R018 逐比特 SHA-256 一致（`True`）。
- `[已验证]` `l1_showcase (hardened, R026 Final)` 正式 10 种子（`100–109`）：**`10/10` 满 500 步**、0 掉球、0 碰撞、410 / 410.0 级联、**`0/10` 关节越限**、腕力峰值 **`38.7%`**。

### 4.2 正式十种子（`100–109`）演进对比表

来源：`.\.venv\Scripts\python.exe -m experiments.r026_formal_accept`（输出于 [`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/formal_acceptance.md) 与 [`formal_acceptance.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/formal_acceptance.json)）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| `l2_mild` | R025-SoftBase | 2/10 | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| `l2_mild` | R025 Final | 2/10 | 30% | 50% | 411 / 82.1 | 93.0 | 4/10 | **89.7%** |
| `l2_mild` | **R026 Final (`r026_ac_dt_dT_ret165`)** | **2/10** | **30%** | 50% | **411 / 82.2** | 92.0 | 4/10 | 92.3% |
| `l3_vision_mild` | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| `l3_vision_mild` | R025-SoftBase | **1/10** | **20%** | 70% | **411 / 47.9** | 76.0 | **0/10** | **60.8%** |
| `l3_vision_mild` | R025 Final | 0/10 | 30% | 70% | 294 / 29.4 | 76.5 | **0/10** | 84.7% |
| `l3_vision_mild` | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | **20%** | 80% | 348 / 34.8 | 81.5 | **0/10** | **60.8%** |
| `l3_vision_moderate` | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| `l3_vision_moderate` | R025-SoftBase | 0/10 | 70% | 30% | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| `l3_vision_moderate` | R025 Final | 0/10 | 70% | 30% | **83 / 11.3** | 87.5 | 5/10 | **97.7%** |
| `l3_vision_moderate` | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | 70% | 30% | 58 / 9.7 | **103.5** | 5/10 | 98.2% |
| `l2_moderate` | R024 `dwell24_open` | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| `l2_moderate` | R025-SoftBase | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | **91.2%** |
| `l2_moderate` | R025 Final | 0/10 | **40%** | 60% | 0 / 0.0 | 48.5 | 3/10 | **91.2%** |
| `l2_moderate` | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | 60% | **40%** | 0 / 0.0 | **49.5** | 3/10 | 94.2% |

### 4.3 30 种子开发集（`20–49`）vs 10 种子正式集（`100–109`）泛化对照

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R025-SoftBase | 4/30 (13.3%) | 411 / 64.6 | 10/30 | 94.6% | 2/10 (20%) | 411 / 82.1 | 4/10 | 92.3% |
| `l2_mild` | R025 Final | 4/30 (13.3%) | 411 / 72.8 | 9/30 | 100.0% | 2/10 (20%) | 411 / 82.1 | 5/10 | 89.7% |
| `l2_mild` | **`R026 Final`** | **8/30 (26.7%)** | **414 / 123.9** | 11/30 | 94.6% | 2/10 (20%) | 411 / 82.2 | 5/10 | 92.3% |
| `l3_vision_mild` | R025-SoftBase | 5/30 (16.7%) | 411 / 80.9 | 14/30 | 93.5% | **1/10 (10%)** | **411 / 47.9** | 7/10 | **60.8%** |
| `l3_vision_mild` | R025 Final | **8/30 (26.7%)** | **411 / 123.3** | 13/30 | 96.8% | 0/10 (0%) | 294 / 29.4 | 7/10 | 84.7% |
| `l3_vision_mild` | **`R026 Final`** | 5/30 (16.7%) | 413 / 76.9 | 15/30 | 94.6% | 0/10 (0%) | 348 / 34.8 | 8/10 | **60.8%** |
| `l3_vision_moderate` | R025-SoftBase | 0/30 (0.0%) | 179 / 14.3 | 16/30 | 96.8% | 0/10 (0%) | 61 / 8.0 | 3/10 | 98.2% |
| `l3_vision_moderate` | R025 Final | 0/30 (0.0%) | 140 / 7.4 | 17/30 | 95.4% | 0/10 (0%) | **83 / 11.3** | 3/10 | **97.7%** |
| `l3_vision_moderate` | **`R026 Final`** | 0/30 (0.0%) | **239 / 20.0** | **13/30** | 97.7% | 0/10 (0%) | 58 / 9.7 | 3/10 | 98.2% |

---

## 5. 结果分析与待决问题

1. `[已验证]` **`R026 Final` 的真实边界**：在 30 种子 `l2_mild` 上，弹道防撞预演器把满步数翻倍至 `8/30`（平均级联 `64.6 -> 123.9`）、`l3_vision_moderate` 最长/平均级联推至 `239/20.0`，且在正式集保持 `l3_vision_mild` `0/10` 越限与 `60.8%` 低腕峰、`l2_mild` 掉球率降至 `30%`。然而在未见 10 种子 `100–109` 上，`l3_vision_mild` 仍出现 `80%` 空中碰撞（`0/10` 满步）、`l2_mild` 仍为 `50%` 碰撞。
2. `[推断]` **未能压低全部空中碰撞与 2 号球掉球的结构性原因**：
   - **抛前滑移方差主导首轮交叉净距**：仅通过 `dt + dT` 微调无法补偿手掌内 `39 mm` 外偏与 `dv_y ≈ -0.25 m/s` 离散滑移；
   - **空间错层 `dX/dY` 在 `ScoopArc` 上存在耦合瓶颈**：30 种子消融已证实 `dX` 能直降 `20%` 碰撞（`40 -> 32`），但受限于当前 `LOAD` 与窄掌（88 mm）滚落动力学，中段改写 `scoop_low` 会放大 `drops`。后续需研究**在接球入掌瞬间（`_begin_scoop` 起点即确定整条 `ScoopArc`）而非 `LOAD` 末段才修改 `dX` 错道平面**，并针对 2 号球 `ScoopArc` 减速段微空飘做专门的掌仰角/指腹包络优化。
3. **待决问题**：
   - 未见正式集 `100–109` 偏小的 10 种子样本（尤其 `l3_vision_mild` 与 `SoftBase` 相比差 1 局）凸显受扰成功率在 10 种子上仍有波动，下一轮如需追求稳定 `>= 5/10`，必须解决 `_begin_scoop` 起始全段前后错道规划与 2 号球回抛防滑脱，而不应仅靠调节标量防撞阈值。
   - 本轮未修改 `00_PROJECT.md` 与 `01_ARCHITECTURE.md`，无未报批架构变更。

---

## 6. PowerShell `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 验证退出码 0）

在仓库根目录 PowerShell 运行（先播 `R025-SoftBase`，再播 `R026 Final`）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 1) l2_mild 对比：R025-SoftBase vs R026 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_softbase.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 2) l3_vision_mild 对比：R025-SoftBase vs R026 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_softbase.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 3) l3_vision_moderate 对比：R025-SoftBase vs R026 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_softbase.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r026_anticollision_relay\selected_r026_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
```
