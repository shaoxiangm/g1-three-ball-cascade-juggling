# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前里程碑：**`v2.0-sim2real` 已封版**（R030 收官，冻结代码 `8580d3b`）
- 上一轮结果：完成（单一统一配置 [`selected_v2_unified.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r030_v2_release/selected_v2_unified.json) 合体并一次性通过 5 档正式 10 种子验收，`L1 legacy` SHA-256 一致于 R018；未运行 `git push`，留待本地确认）

## 环境与核心基线

- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（8 核 CPU，并行与验收设 `$env:OMP_NUM_THREADS='1'`、`$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 冻结代码与标签：代码提交 `8580d3b`，注释标签 `v2.0-sim2real`（指向 R030 report 提交），腰部自由度锁定，全部 14 个 Dex3-1 手指执行器开启 `L2Disturbance(..., include_fingers=True)`。
- `[已验证]` 回归门控（`8580d3b`）：`smoke_all_phases` PASS，`verify_throw_gate` 返回 `Legacy matches R018: True` 与 `complete sensorless gate: True`。

## `v2.0-sim2real` 单一配置正式 10 种子（`100–109`）成绩

使用同一份 `results/g1_r030_v2_release/selected_v2_unified.json`（依 `self.vision_settings is not None` 合法切换参数）：

- `[已验证]` **`l1_showcase`**：**`10/10`** 满 500 步、0% 掉球、0% 碰撞、`411 / 411.0` 净级联、0/10 越限、腕峰 `41.5%`。
- `[已验证]` **`l2_mild`**：**`2/10`** 满 500 步、40% 掉球、40% 碰撞、`411 / 82.1` 净级联、2/10 越限、腕峰 `97.3%`。
- `[已验证]` **`l3_vision_mild`**：**`3/10`** 满 500 步、20% 掉球、50% 碰撞、`410 / 123.0` 净级联、**`0/10` 越限**、腕峰 **`61.0%`**。
- `[已验证]` **`l3_vision_moderate`**：**`2/10`** 满 500 步、50% 掉球、30% 碰撞、`411 / 93.5` 净级联、1/10 越限、腕峰 `98.9%`；已导出 `seed=100` 满 500 步展示 GIF（`405` 净级联、`68.4%` 腕峰，本地保留未入库）。
- `[已验证]` **`l2_moderate`**：`0/10` 满 500 步、90% 掉球、10% 碰撞、3/10 越限、腕峰 `94.3%`。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r030_v2_release
```
