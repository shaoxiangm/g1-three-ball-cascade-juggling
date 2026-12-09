# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R028 · Dex3-1 深碗包络（联合前馈重标定）+ 中度噪声腕峰抑制
- 上一轮结果：部分完成（冻结代码 `8293d1b`；`L1 legacy` 与 R018 SHA-256 一致；`L1 hardened` `30/30` 与 `10/10` 满步零越限；2 号球微空飘由 `11.5–14.0 mm` 压至 **`0.00–2.28 mm`**；30 种子消融选中 `R028 Final` (`DC + ModB`) 合计 `19/90` 满步、碰撞腰斩 `36 -> 19`；正式集 `l3_vision_mild` 碰撞压至 `20%` (`2/10` 满步)、`l3_vision_moderate` 净级联 `39 -> 314`，但 `l2_mild` 正式集掉球回落至 `0/10`）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.\.venv\Scripts\python.exe`（并行与验收需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（`Legacy matches R018: True`）。
- `[已验证]` `l1_showcase (hardened, R028 Final)`：开发 `30/30`、正式 `10/10` 满 500 步、0 掉球、0 碰撞、409 / 409.0 级联、0 越限（腕峰 `43.6%`）；`R028 DC Only` 亦 `30/30` 与 `10/10`（411 / 411.0，腕峰 `41.5%`）。

## 当前最优配置现状（开发 30 种子 `20–49` vs 正式 10 种子 `100–109`）

- `[已验证]` **`R028 Final`**（`DC + ModB`，[`selected_r028_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/selected_r028_final.json)，深碗包络 + 前馈重标定 + `ModB` 腕/参考滤波 + 手指 L2 噪声）：
  - 开发 30 种子：`l2_mild` `7/30` (`411/95.6`)、`l3_vision_mild` **`11/30`** (**`411/166.9`**, `coll=3/30`)、`l3_vision_moderate` **`1/30`** (`410/34.8`)。
  - 正式 10 种子：`l2_mild` `0/10` (`19/1.9`, `coll=20%`)；`l3_vision_mild` **`2/10`** (`410/81.8`, **`coll=20%`**, `wf=76.6%`)；`l3_vision_moderate` `0/10` (**`314/31.4`**)；`l2_moderate` `0/10` (`coll=10%, viol=1/10`, **`wf=86.8%`**)。
- `[已验证]` **`R028 DC Only`**（[`selected_r028_deep_cradle.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r028_deep_cradle_mod_filter/selected_r028_deep_cradle.json)）：正式 `l2_mild` **`2/10`** (`411/82.1`, `wf=96.3%`)、`l3_vision_mild` `1/10` (`coll=30%`)。
- `[已验证]` 历史对照 **`R027 Final`**（`16/90`, 正式 `l2_mild 1/10`, `l3_vision_mild 2/10`）与 **`R027 FC-Only`**（正式 `l3_vision_mild 3/10`, `drop=10%, wf=57.8%`）。
- `[推断]` 待解决：`ModB`（`ref_filter_wn=34, wrist_lead_scale=0.72`）在 `l3_vision_mild/moderate` 大幅降碰撞但削弱了 `l2_mild` 抗漂移响应；后续应将视觉降噪平滑与纯 `L2` 模式解耦并压制长程腕部限位前冲。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r028_formal_accept
```
