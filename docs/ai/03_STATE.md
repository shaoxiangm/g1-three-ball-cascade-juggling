# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R027 · Dex3-1 动态浅碗控球（含全套 L2 噪声）与起点 `dX` 错道
- 上一轮结果：部分完成（代码提交 `4d8c406`；停用 PPO/CMA-ES；`L1 legacy` SHA-256 逐比特匹配 R018、`L1 hardened` `30/30` 与 `10/10` 满步零越限；`R027 Final` 在 30 开发种子合计 `16/90` 满步，正式集 `l3_vision_mild` 达 `2/10` 满步/`116.8` 均净级联/`62.8%` 腕峰，`R027 FC-Only` 正式集 `l3_vision_mild` 达 `3/10` 满步/`123.1` 均净级联/`10%` 掉球/`57.8%` 腕峰；`l2_mild` 正式集 `1/10`）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（并行与验收需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（10/10 满 500 步、0 掉球、0 碰撞、412 步级联）。
- `[已验证]` `l1_showcase (hardened, R027 Final)`：开发 30 种子 `30/30`、正式 10 种子 `10/10` 满 500 步、0 掉球、0 碰撞、411 / 411.0 级联、0 越限（腕峰 **`38.5%`**）。

## 当前最优配置现状（开发 30 种子 `20–49` vs 正式 10 种子 `100–109`）

- `[已验证]` **`R027 Final`**（`r027_combo_clone_r026`，[`selected_r027_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/selected_r027_final.json)，`FingerCradle` + 全套手指 L2 噪声 + `dt+dT<=0` 防撞）：
  - 开发 30 种子：`l2_mild` **`9/30`** (`413/125.2`, `coll=10`)、`l3_vision_mild` **`7/30`** (`413/127.5`, `coll=10`)、`l3_vision_moderate` `0/30` (`194/8.9`)。
  - 正式 10 种子：`l2_mild` `1/10` (`413/43.6`, `viol=1/10, wf=89.5%`)；`l3_vision_mild` **`2/10`** (**`411/116.8`**, `drop=20%, viol=0/10, wf=62.8%`)；`l3_vision_moderate` `0/10` (`39/6.2`)；`l2_moderate` `0/10` (`coll=30%`)。
- `[已验证]` **`R027 FC-Only`**（`r027_fc_clone`，[`selected_r027_fc_only.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r027_dex3_cradle_scoop_dx/selected_r027_fc_only.json)）：正式 `l3_vision_mild` **`3/10`** (**`411/123.1`**, **`drop=10%`**, `viol=0/10`, **`wf=57.8%`**)；开发 `l2_mild` `7/30` (`coll=8`)、`l3_vision_mild` `6/30`。
- `[推断]` 待攻克关键瓶颈：深包络手指（`0.65–0.85`）压制 2 号球 `11–12 mm` 空飘需与起抛前馈速度/时序协同联合重标定，否则单独加大卷曲会破坏 `L1` 对齐。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r027_formal_accept
```
