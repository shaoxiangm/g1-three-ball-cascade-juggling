完成。锁腰 Sim-to-Real 收官轮次 R030 零调参、零训练、零黑盒搜索，完成多传感模式单一配置合法合体与封版 **`v2.0-sim2real`**。在 `src/controllers/cascade_controller.py` 中通过 `_apply_recovery_config` 扩展 `vision_mode_overrides` 合法传感态切换（仅判断控制器已知硬件状态 `self.vision_settings is not None`，绝不读取隐藏噪声幅值或物理真值），并导出唯一默认配置文件 [`selected_v2_unified.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/selected_v2_unified.json)。冻结代码提交 **`8580d3b`** 上，`experiments.smoke_all_phases` 与 `experiments.verify_throw_gate` 全过（`Legacy matches R018: True`、`complete sensorless gate: True`）；使用同一份 `selected_v2_unified.json` 在未见正式十种子（`100–109`）完成全部 5 档一次性验收，同时达成 `l1_showcase 10/10`（0 越限、`41.5%` 腕峰）、`l2_mild 2/10`、`l3_vision_mild 3/10`（0/10 越限、`61.0%` 腕峰）与 **`l3_vision_moderate 2/10`**（`411 / 93.5` 级联），并生成 `v2.0` `l3_vision_moderate` 满 500 步展示 GIF。

## 1. 基线、冻结提交与红线审计

- `[已验证]` 本轮开始时 HEAD：`990d074`（`R029: report`），工作区既有未提交项（`D results/figures_videos/*.gif` 与 untracked `docs/resources/*.md`）保持原样未触碰。
- `[已验证]` 冻结代码提交：**`8580d3b`**（`8580d3ba725f1419cbbbab3d4f14d6e6c747223f`，`R030: unify sensor-mode config for v2.0-sim2real`）。
- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（8 核 CPU，强制 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 红线核验：
  - 未做任何新参数搜索、未跑 30 种子扫参、未启动 RL/CMA-ES；
  - 未修改 `docs/ai/00_PROJECT.md`、`docs/ai/01_ARCHITECTURE.md` 与 `src/assets/juggler.xml`，保持腰部锁定；
  - 全部 R019/R020 噪声、延迟、丢帧与物理漂移幅值 100% 保留，且全部 14 个 Dex3-1 手指驱动继续开启 `L2Disturbance(..., include_fingers=True)`；
  - `selected_v2_unified.json` 仅依 `self.vision_settings is not None` 切换：无视觉模式（`None`）完全沿用 `R029 Final`（`DeepCradle` + `ol82` + 无重度视觉低通），有视觉模式（`not None`）自动切换为 `R029 Sweet102+Dec`（`sc_im102_t52_s105_ol88` + `ModB` 平滑）。

---

## 2. 冻结代码 `8580d3b` 回归守护验证

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：exit 0，Phase 1/2/3 全部 PASS。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：exit 0，输出 `Legacy matches R018: True, complete sensorless gate: True`（100–109 最小球心距 `120.34–122.57 mm`）。

---

## 3. 单一配置 `selected_v2_unified.json` 正式十种子（`100–109`）5 档验收

来源：`.\.venv\Scripts\python.exe -m experiments.r030_v2_release`（[`formal_acceptance.md`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/formal_acceptance.md)、[`formal_acceptance.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/formal_acceptance.json)）。

| 压测档位 | 满 500 步 | 掉球率 | 空中碰撞率 | 最长 / 平均净级联 | 中位步数 | 越限局数 | 腕峰力矩 | 最小限位余量 (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | **10/10** | **0%** | **0%** | **411 / 411.0** | **500.0** | **0/10** | **41.5%** | `+0.1727` |
| `l2_mild` | **2/10** | 40% | 40% | **411 / 82.1** | 75.0 | 2/10 | 97.3% | `-0.1246` |
| `l3_vision_mild` | **3/10** | **20%** | 50% | **410 / 123.0** | 77.5 | **0/10** | **61.0%** | `+0.1676` |
| `l3_vision_moderate` | **2/10** | 50% | 30% | **411 / 93.5** | 79.5 | **1/10** | 98.9% | `-0.1064` |
| `l2_moderate` | 0/10 | 90% | 10% | 0 / 0.0 | 55.0 | 3/10 | 94.3% | `-0.1826` |

- `[已验证]` 单份配置在 5 档全部逐项复现目标指标：`l1_showcase 10/10` 零越限、`l2_mild 2/10`（`s103/s106` 跑满）、`l3_vision_mild 3/10` 零越限与 `61.0%` 腕峰（`s102/s106/s109` 跑满）、`l3_vision_moderate 2/10`（`s100/s103` 跑满，分别是 405 与 411 步净级联）。

---

## 4. `v2.0` 统一配置 `l3_vision_moderate` 满 500 步展示 GIF 与 CLI 验证

- `[已验证]` 离屏渲染 GIF（`obs_lab_34`，`480×360`，未提交 Git）：
  - [`v2_unified_l3_vision_moderate_s100_full500_step500.gif`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/gifs/v2_unified_l3_vision_moderate_s100_full500_step500.gif)（`2,050,425 B` / `2002.4 KB`，171 帧，`GIF89a` 文件头校验通过，`seed=100`，500 步跑满，无碰撞连续级联 **405 步**，27 次接球，`wrist_peak=68.4%`，`min_margin=+0.1428 rad`；清单见 [`gif_manifest.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/gif_manifest.json)）。
- `[已验证]` 以下 4 条 CLI 命令均以 `--episodes 1 --camera obs_lab_34` 无渲染验证退出码为 0（其中 `l1_showcase` 500 步 / 411 级联 / 落点误差 0.009 m，`l3_vision_moderate` 500 步 / 405 级联 / 落点误差 0.008 m；将 `--episodes 1` 改为 `--episodes 10` 可覆盖 `100–109` 全部满步种子）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l1_showcase --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
```
