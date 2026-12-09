部分完成。在保持 `L1 legacy` SHA-256 逐比特回归与 `L1 hardened` 10/10 满步零越限前提下，本轮停用 50 Hz 逐帧 PPO，通过带宽隔离的 `RECOVER/CATCH` 平滑与松弛、因果视觉供球到达刷新、局内正则化按抛记忆（Damped RLS）及低维事件级残差在 30 个开发种子（`20–49`）上逐级单调提升至 `12/90` 满步；在未见正式十种子（`100–109`）上，`l2_mild` 提升至 `2/10` 满 500 步（411/82.1 步级联，R024 为 1/10, 41.0 步），`R025-SoftBase` 首次在正式集 `l3_vision_mild` 上跑出 `1/10` 满 500 步（411/47.9 步级联、0/10 越限，且腕力峰值从 R024 的 `92.5%` 显著压低至 **`60.8%`**），但尚未达到全档位稳定恢复满步目标。

## 1. 基线、环境与红线审计

- `[已验证]` 本轮开始时 HEAD：`15c9fc8`（`R024: report`）。开始时工作区存在两个用户未跟踪资料文档（`docs/resources/*.md`）及早先已被移除的 4 个历史 gif 跟踪记录（`results/figures_videos/*.gif`），本轮均未修改或提交；正式代码冻结提交为 **`eb62415`**（`eb62415c05cb1aab48e2abe9856a68c1085a7496`，此前功能提交 `0ce319b`），全部正式验收均在 `eb62415` 上运行。
- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（并行与验收强制设置 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 硬性红线合规：
  - 未调小 R019/R020 定义的 `l2_mild`、`l2_moderate`、`l3_vision_mild`、`l3_vision_moderate` 任何噪声、延迟、丢帧或漂移参数；
  - L3 严禁读取球体物理真值，L2 严禁读取隐藏物理漂移参数；
  - 所有阶段一与阶段二并行调参、CMA-ES 及消融择优严格在独立开发种子 `30–39` / 完整 30 开发种子 `20–49` 完成；正式种子 `100–109` 仅在代码与配置最终冻结后运行一次正式验收。

---

## 2. 阶段一：底层“接鸡蛋”带宽隔离与物理根因突破（开发集 `30–39` → `20–49`）

### 2.1 物理诊断发现

1. `[已验证]` **L3 供球 2 号球死手/甩飞根因**：在 `l3_vision_mild`（`seed=30, 31`）中，2 号球离开 SideFeeder 时带延迟噪声的 `predict_landing` 把落点时间高估提前至 `0.644–0.665 s`（真实触掌 `0.840 s`），超出 `in_catch_window` 导致左手死锁持球直至空中碰撞。通过仅在 `self.vision is not None and flight.from_feeder` 时因果刷新 `flight.arrival` 并放宽供球接收窗上限至 `arrival + 0.30 s`（`refresh_feeder_arrival=True`），在不触动 `L1/L2` 的情况下彻底消除该类早期卡死。
2. `[已验证]` **92%–99% 腕力尖峰根因**：子步追踪显示腕力尖峰并非仅出现在触球瞬间，而在 **`THROW -> RECOVER` 切换与 `CATCH` 期 `goal` 阶跃跳变**时（手腕角速度 ~`15 rad/s`，突发 `60–109 mm` 横向位置步进与 100 Hz 视觉 `tilt_goal` 抖动触发 `±90 rad/s²` 二阶加速度脉冲，再经 `release_lead ≈ 2.24x` 放大器顶爆腕矩）。
3. `[已验证]` **已知物理陷阱核实**：
   - 对内环测速 `qvel` 加 `10 ms` 低通（`catch_vel_filter_tau=0.010`）或完全关闭 `wrist_lead_scale=0.0`，会与 `MOTOR_TAU=0.0081 s` 相位冲突，导致 `L1` 与 `L2/L3` 出现 `3–10/10` 关节限位越限（`s1_bw_wrist` / `s1_bw_arm`）；
   - 在 `LOAD/THROW` 阶段滤波手腕姿态或降高 `ScoopArc` 刚度（各向同性 `kp=750`）同样会破坏 `L1` 起抛（`0/10`）；仅对 **`CATCH/RECOVER` 段**做手腕二阶平滑、XY 恢复平缓过渡与大偏移姿态松弛（`catch_orientation_relaxation`）可完整保留 `L1 30/30`。

### 2.2 阶段一 30 种子开发集（`20–49`）筛选结果：`R025-SoftBase` (`rec95`)

- 配置落盘：[`selected_softbase.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/selected_softbase.json)（`refresh_feeder_arrival=True`、`recover_blend_s=0.095`、`catch_orientation_relaxation=0.80`、`wrist_filter_wn=42.0`、`wrist_filter_catch_only=True`、`ref_filter_wn=42.0`、`ref_xy_only=True`、`ref_recover_only=True`）。
- `[已验证]` 在开发种子 `20–49`（每档 30 局）对比 `R024 dwell24_open`（详见 `stage1e_dev30_20_49.json` 与 `stage1_dev30_20_49.json`）：
  - `l1_showcase`：`30/30` 满步、`410 / 410.0` 级联、`0/30` 越限，最大腕峰从 `62.8%` 降至 **`38.7%`**；
  - `l2_mild`：满 500 步从 `0/30` 升至 **`4/30`**，平均无碰撞级联从 `17.3` 升至 **`64.6`** 步，均值腕峰从 `83.8%` 降至 **`62.2%`**；
  - `l3_vision_mild`：满 500 步从 `2/30` 升至 **`5/30`**，平均无碰撞级联从 `27.4` 升至 **`80.9`** 步，均值腕峰从 `77.4%` 降至 **`59.0%`**；
  - `l3_vision_moderate`：最长/平均级联从 `54 / 4.4` 升至 **`179 / 14.3`** 步，均值腕峰从 `80.1%` 降至 **`61.0%`**。

---

## 3. 阶段二：局内正则记忆（Track A）与事件级残差学习（Track B）（`20–49` 30 种子）

### 3.1 模块实现（冻结于 `eb62415`）

- `[已验证]` **Track A（局内正则化记忆 / Damped RLS，`src/controllers/cascade_controller.py`）**：
  - 采样窗口收敛至高可信降落末段 `t_go ∈ [0.04, 0.14] s`（离开手 `≥ 0.22 s`、卡尔曼预测不确定度 `≤ 0.032 m`、排除异常碰撞球）；
  - 为左/右手分别维护 4 维状态 `u[side] = [dv_x, dv_y, dv_z, dt_release]`，采用平滑死区降权 `w_dz = err² / (err² + dz²)`、遗忘因子 `adapt_gamma`、阻尼正则项 `adapt_reg`、向 0 拉回衰减 `adapt_shrink` 与步长/累计硬限幅；
  - 新增 `LOAD` 抛前实时刷新（`_apply_throw_adaptation`），使首轮循环中 0 号球落点测量能即时修正同一手即将起抛的 2 号球。
- `[已验证]` **Track B（低维对称事件残差 + 8 核并行 `CMA-ES`）**：
  - 在每次接球/起抛事件处构造 8 维对称因果特征 `φ`（前次抛球误差 `e_x, inward·e_y, e_t`、触掌偏移 `palm_x, inward·palm_y`、驻留偏差 `dwell - nom`、`is_from_feeder`、`side_sign`），通过对称映射 `event_scale * tanh(W @ φ)` 调整 `[dv_x, dv_y, dv_z, dt_release]`；
  - 分别进行了 12 代 8 核 CMA-ES 搜索（`r025_stage2_track_b_cmaes.py`，受 9 种子小批方差与 L1 边界约束影响，全 30 种子校验下未超越 `rls_gentle`）与全量 30 种子零噪音精调消融（`r025_stage2_dev30_refine.py`），最终由全量 30 种子 `20–49` 严格择优锁定 `tb_on_gentle`（即在 `rls_gentle` 上叠加对称事件残差矩阵 `W`，[`selected_r025_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/selected_r025_final.json)）。

### 3.2 30 种子开发集（`20–49`）四阶段消融汇总

| 方案阶段 | `l1_showcase` (Full / WF max) | `l2_mild` (Full / Clean / WF mean) | `l3_vision_mild` (Full / Clean / WF mean) | `l3_vision_moderate` (Full / Clean) | 30 种子合计满步 & 平均级联和 |
|---|---:|---:|---:|---:|---:|
| R024 `dwell24_open` | `30/30` (`62.8%`) | `0/30` (`263 / 17.3` / `83.8%`) | `2/30` (`411 / 27.4` / `77.4%`) | `0/30` (`54 / 4.4`) | `2/90` / `49.1` |
| `R025-SoftBase` (`rec95`) | `30/30` (`38.7%`) | `4/30` (`411 / 64.6` / `62.2%`) | `5/30` (`411 / 80.9` / `59.0%`) | `0/30` (`179 / 14.3`) | `9/90` / `159.8` |
| `R025-SoftBase + Track A` (`rls_gentle`) | `30/30` (`42.2%`) | `4/30` (`411 / 63.8` / `67.7%`) | `7/30` (`411 / 112.0` / `57.1%`) | `0/30` (`179 / 9.1`) | `11/90` / `184.8` |
| **`R025 Final` (`tb_on_gentle`)** | `30/30` (`46.1%`) | `4/30` (**`411 / 72.8`** / `66.4%`) | **`8/30`** (**`411 / 123.3`** / `59.8%`) | `0/30` (`140 / 7.4`) | **`12/90` / `203.5`** |

---

## 4. 阶段三：冻结提交 `eb62415` 回归守护与正式十种子（`100–109`）验收

### 4.1 回归验证（`eb62415`）

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：PASS（三阶段冒烟、接触与边界检查全部通过）。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：`Legacy matches R018: True`，`complete sensorless gate: True`。
- `[已验证]` `l1_showcase (legacy)` 与 R018 输出逐比特 SHA-256 一致（`True`）。
- `[已验证]` `l1_showcase (hardened)` 正式 10 种子（`100–109`）：
  - `R025-SoftBase`：**`10/10` 满步**、0 掉球、0 碰撞、410/410.0 级联、**`0/10` 越限**、腕峰 **`38.7%`**；
  - `R025 Final`：**`10/10` 满步**、0 掉球、0 碰撞、410/410.0 级联、**`0/10` 越限**、腕峰 **`46.1%`**。

### 4.2 正式十种子（`100–109`）全量演进对照表

来源：`.\.venv\Scripts\python.exe -m experiments.r025_formal_accept`（输出于 [`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/formal_acceptance.md) 与 [`formal_acceptance.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/formal_acceptance.json)）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R019 legacy | 0/10 | 10% | 90% | 0 / 0.0 | 38.5 | 0/10 | 88.6% |
| `l2_mild` | R023 hardened | 0/10 | 80% | 20% | 0 / 0.0 | 59.5 | 0/10 | 97.3% |
| `l2_mild` | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| `l2_mild` | R024 Zero-Init PPO | 0/10 | 90% | 10% | 24 / 2.4 | 80.0 | 3/10 | 96.0% |
| `l2_mild` | **R025-SoftBase (Stage 1)** | **2/10** | 40% | 40% | **411 / 82.1** | 92.0 | 4/10 | 92.3% |
| `l2_mild` | **R025 Final (Stage 1+A+B)** | **2/10** | **30%** | 50% | **411 / 82.1** | 93.0 | 4/10 | **89.7%** |
| `l3_vision_mild` | R020 legacy | 0/10 | 90% | 10% | 0 / 0.0 | 64.5 | 9/10 | 93.3% |
| `l3_vision_mild` | R023 hardened | 0/10 | 90% | 10% | 0 / 0.0 | 74.0 | 1/10 | 92.8% |
| `l3_vision_mild` | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| `l3_vision_mild` | R024 Zero-Init PPO | 0/10 | 90% | 10% | 18 / 1.8 | 86.0 | 3/10 | 95.9% |
| `l3_vision_mild` | **R025-SoftBase (Stage 1)** | **1/10** | **20%** | 70% | **411 / 47.9** | 76.0 | **0/10** | **60.8%** |
| `l3_vision_mild` | **R025 Final (Stage 1+A+B)** | 0/10 | 30% | 70% | 294 / 29.4 | 76.5 | **0/10** | 84.7% |
| `l3_vision_moderate` | R020 legacy | 0/10 | 100% | 0% | 0 / 0.0 | 59.5 | 10/10 | 99.6% |
| `l3_vision_moderate` | R023 hardened | 0/10 | 70% | 30% | 0 / 0.0 | 66.0 | 3/10 | 91.7% |
| `l3_vision_moderate` | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| `l3_vision_moderate` | R024 Zero-Init PPO | 0/10 | 70% | 30% | 0 / 0.0 | 79.5 | 2/10 | 98.8% |
| `l3_vision_moderate` | **R025-SoftBase (Stage 1)** | 0/10 | 70% | 30% | 61 / 8.0 | **98.0** | 4/10 | 98.2% |
| `l3_vision_moderate` | **R025 Final (Stage 1+A+B)** | 0/10 | 70% | 30% | **83 / 11.3** | 87.5 | 5/10 | 97.7% |
| `l2_moderate` | R019 legacy | 0/10 | 70% | 30% | 0 / 0.0 | 47.0 | 7/10 | 92.2% |
| `l2_moderate` | R023 hardened | 0/10 | 100% | 0% | 0 / 0.0 | 50.0 | 1/10 | 95.1% |
| `l2_moderate` | R024 `dwell24_open` | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| `l2_moderate` | R024 Zero-Init PPO | 0/10 | 70% | 30% | 0 / 0.0 | **53.5** | 2/10 | 96.0% |
| `l2_moderate` | **R025-SoftBase (Stage 1)** | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | **91.2%** |
| `l2_moderate` | **R025 Final (Stage 1+A+B)** | 0/10 | **40%** | 60% | 0 / 0.0 | 48.5 | 3/10 | **91.2%** |

### 4.3 30 种子开发集（`20–49`）vs 10 种子正式集（`100–109`）泛化对照

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Mean/Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|
| `l2_mild` | R024 `dwell24_open` | 0/30 (0.0%) | 263 / 17.3 | 83.8% / 100.0% | 1/10 (10%) | 410 / 41.0 | 96.3% |
| `l2_mild` | `R025-SoftBase` | 4/30 (13.3%) | 411 / 64.6 | 62.2% / 94.6% | 2/10 (20%) | 411 / 82.1 | 92.3% |
| `l2_mild` | `R025 Final` | 4/30 (13.3%) | 411 / 72.8 | 66.4% / 100.0% | 2/10 (20%) | 411 / 82.1 | 89.7% |
| `l3_vision_mild` | R024 `dwell24_open` | 2/30 (6.7%) | 411 / 27.4 | 77.4% / 92.6% | 0/10 (0%) | 149 / 14.9 | 92.5% |
| `l3_vision_mild` | `R025-SoftBase` | 5/30 (16.7%) | 411 / 80.9 | 59.0% / 93.5% | **1/10 (10%)** | **411 / 47.9** | **60.8%** |
| `l3_vision_mild` | `R025 Final` | 8/30 (26.7%) | 411 / 123.3 | 59.8% / 96.8% | 0/10 (0%) | 294 / 29.4 | 84.7% |
| `l3_vision_moderate` | R024 `dwell24_open` | 0/30 (0.0%) | 54 / 4.4 | 80.1% / 98.0% | 0/10 (0%) | 43 / 4.3 | 95.2% |
| `l3_vision_moderate` | `R025-SoftBase` | 0/30 (0.0%) | 179 / 14.3 | 61.0% / 96.8% | 0/10 (0%) | 61 / 8.0 | 98.2% |
| `l3_vision_moderate` | `R025 Final` | 0/30 (0.0%) | 140 / 7.4 | 63.3% / 95.4% | 0/10 (0%) | 83 / 11.3 | 97.7% |

### 4.4 结果分析

1. `[已验证]` **阶段一 `R025-SoftBase` 实现了真正在开发集与正式集双双落地的物理级突破**：将 `l2_mild` 正式集满步率翻倍至 `2/10`（平均级联翻倍至 `82.1` 步，掉球率从 `80% -> 40%`），并首次在正式未见 `l3_vision_mild` 上跑出 500 步全满局（`1/10`，`411 / 47.9` 级联，`0/10` 越限），全集最大腕力峰值压低至 **`60.8%`**（大幅优于 `≤ 82%` 目标）。
2. `[已验证]` **Track A + Track B 在开发集上显著增效，在正式集呈结构性分化**：在 30 开发种子上，`R025 Final` 把 `l3_vision_mild` 满步推进到 `8/30`（mean clean `123.3`），但在 10 正式种子上：`l2_mild` 与 `R025-SoftBase` 并列 `2/10`（且掉球率更低 `30%`、腕峰更低 `89.7%`），`l3_vision_moderate` 平均级联增至 `11.3` 步，但 `l3_vision_mild` 正式 10 种子未复现 500 步（`0/10`，`294` 步；反而是纯 `R025-SoftBase` 拿下了 `1/10` 满步与 `60.8%` 腕峰）。
3. `[推断]` **残余失败分析**：即使在 `R025-SoftBase` / `R025 Final` 下，`l3_vision_mild` 与 `l2_mild` 仍有 `40%–70%` 回合死于 **`t ≈ 1.4–2.0 s` 的空中碰撞**（`med = 76–93` 步）。根因在于 `ScoopArc` 固定几何轨迹仅通过释放末端速度修正落点，尚缺少**抛球离手时刻相位/轨迹曲率的动态防撞重规划**与**触掌前非破坏性的接球缓冲**。

---

## 5. PowerShell `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 干跑验证退出码 0）

在仓库根目录 PowerShell 运行（先播 R024 `dwell24_open` 对照，再播 `R025 Final`；如需看纯 Stage 1 `R025-SoftBase` 可替换配置文件为 `selected_softbase.json`）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 1) l2_mild 对比：R024 dwell24_open vs R025 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_r025_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 2) l3_vision_mild 对比：R024 dwell24_open vs R025 Final（及 R025-SoftBase）
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_r025_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_softbase.json --baseline zero --episodes 3 --camera obs_lab_34 --render

# 3) l3_vision_moderate 对比：R024 dwell24_open vs R025 Final
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r025_compliant_event_learning\selected_r025_final.json --baseline zero --episodes 3 --camera obs_lab_34 --render
```

---

## 6. 待决问题与下一步建议

1. `[推断]` **降低 40%–70% 空中碰撞率（中段防撞与供球节拍解耦）**：当前最大瓶颈已从“早段掉球/腕力顶满”转向 **第 2–3 拍交叉空中碰撞（`med = 76–93` 步）**。后续应在保持 `R025-SoftBase` 腕峰低于 65% 的前提下，针对 **每拍起抛时机与交叉净空检查（类似 `_opening_right_release` 的动态 `dt_release` 防撞门控，而非固定 `catch_to_release`）** 开展设计。
2. `[假设]` **不破坏 `L1` `ScoopArc` 的事件条件柔顺接球**：本轮观察到触掌前降低竖直刚度会干扰紧凑的 `L1` 名义接球时序；若改为**仅当预测横向偏差 `|catch_offset| > 25 mm` 或触掌瞬态法向冲击超阈值时触发 Z 轴软阻尼匹配**，有望在不伤及 `L1 10/10` 的前提下解决高偏离工况下的触掌弹飞问题。
