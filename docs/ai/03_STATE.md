# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R029 · 感知/执行滤波解耦 + 边缘限位缓冲 + `EdgeRecenter` + `SweetCradle` + 诊断 GIF
- 上一轮结果：部分完成（冻结代码 `9af1842`；`L1 legacy` SHA-256 一致于 R018；`L1 hardened` `30/30` 与 `10/10` 满步零越限；30 种子均衡门控选中 `R029 Final` (`R029_Decoupled`) 达 `19/90` 满步与 `l3_vision_mild 12/30` 历史新高，在正式集 `100–109` 将 `l2_mild` 从 `0/10` 恢复至 `2/10`、保持 `l3_vision_mild 2/10` 碰撞 `20%`；对照 `R029 Sweet102+Dec` 在正式集 `l3_vision_moderate` 首次破零至 `2/10` 满步；已导出 6 个 `obs_lab_34` 诊断 GIF）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（并行与验收需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（`Legacy matches R018: True`）。
- `[已验证]` `l1_showcase (hardened, R029 Final)`：开发 `30/30`、正式 `10/10` 满 500 步、0 掉球、0 碰撞、411 / 411.0 级联、0 越限（腕峰 `41.5%`）。

## 当前最优配置现状（开发 30 种子 `20–49` vs 正式 10 种子 `100–109`）

- `[已验证]` **`R029 Final`**（`R029_Decoupled`，[`selected_r029_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/selected_r029_final.json)，深碗包络 `im=1.05` + `vision is not None` 滤波解耦 + 边缘限位缓冲 + L2 手指噪声）：
  - 开发 30 种子：`l2_mild` `7/30` (`411/94.4`, `coll=7`)、`l3_vision_mild` **`12/30` (40.0%, `411/168.5`, `coll=3`)**、`l3_vision_moderate` `0/30` (`318/33.4`)。
  - 正式 10 种子：`l2_mild` **`2/10`** (`411/82.1`, `drop=40%`)；`l3_vision_mild` **`2/10`** (`410/81.8`, **`coll=20%`**, `wf=76.6%`)；`l3_vision_moderate` `0/10` (`314/31.4`)；`l2_moderate` `0/10` (`coll=10%, wf=94.3%`)。
- `[已验证]` **`R029 Sweet102+Dec`**（[`selected_r029_sweet_cradle.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r029_edge_recenter_sweetspot/selected_r029_sweet_cradle.json)，`sc_im102_t52_s105_ol88` + 模块 A）：
  - 正式 10 种子：`l3_vision_mild` **`3/10`** (`410/123.0`, `drop=20%, viol=0/10, wf=61.0%`)、**`l3_vision_moderate` `2/10`（历史首次破零，`411/93.5`, `viol=1/10`）**；`l2_mild` `0/10`；开发集 `l3_vision_moderate` **`5/30` (`411/87.7`)**。
- `[推断]` 待解决：`R029 Sweet102+Dec`（早脆 `88 ms` 开手）在视觉模式全面领先而 `L2` 偏弱，`R029 Final` 均衡稳守；下轮应融合按模式自适应开手时序，统一吃下 `L2` 与 `L3 Moderate`。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r029_formal_accept
.\.venv\Scripts\python.exe -m experiments.r029_render_gifs
```
