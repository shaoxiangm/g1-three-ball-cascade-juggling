# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R026 · 弹道防撞预演器、接力速度匹配与 30 种子正交消融
- 上一轮结果：部分完成（代码提交 `f5bb35a`；停用 PPO/CMA-ES；`L1 legacy` SHA-256 逐比特匹配 R018、`L1 hardened` `30/30` 与 `10/10` 满步零越限；`R026 Final` 在 30 开发种子将 `l2_mild` 满步翻倍至 `8/30`、均净级联 `123.9`，正式集 `l2_mild` `2/10` 掉球率降至 `30%`、`l3_vision_mild` `0/10` 越限且腕峰 `60.8%`，但正式集碰撞仍为 `50%–80%`）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（并行与验收需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（10/10 满 500 步、0 掉球、0 碰撞、412 步级联）。
- `[已验证]` `l1_showcase (hardened, R026 Final)`：开发 30 种子 `30/30`、正式 10 种子 `10/10` 满 500 步、0 掉球、0 碰撞、410 / 410.0 级联、0 越限（腕峰 **`38.7%`**）。

## 当前最优配置现状（开发 30 种子 `20–49` vs 正式 10 种子 `100–109`）

- `[已验证]` **`R026 Final`**（`r026_ac_dt_dT_ret165`，[`selected_r026_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r026_anticollision_relay/selected_r026_final.json)，含有效离手模型 `dt + dT<=0` 防撞预演器，已通过 30 种子消融淘汰无净增益的 `RelayCatch`、`3-axis dX` 与 `Gentle_RLS`）：
  - 开发 30 种子：`l2_mild` **`8/30`** (`414/123.9`, `coll=11, drop=11`)、`l3_vision_mild` `5/30` (`413/76.9`, `coll=15, drop=10`)、`l3_vision_moderate` `0/30` (`239/20.0`, `coll=13`)。
  - 正式 10 种子：`l2_mild` `2/10` (`411/82.2`, `drop=30%, coll=50%, wf=92.3%`)；`l3_vision_mild` `0/10` (`348/34.8`, `drop=20%, coll=80%, viol=0/10, wf=60.8%`)；`l3_vision_moderate` `0/10` (`58/9.7`, `med=103.5`)；`l2_moderate` `0/10` (`coll=40%`)。
- `[已验证]` **`R025-SoftBase`**（[`selected_softbase.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/selected_softbase.json)）：正式 10 种子 `l2_mild` `2/10` (`411/82.1`, `drop=40%`)、`l3_vision_mild` `1/10` (`411/47.9`, `0/10` 越限, `wf=60.8%`)。
- `[推断]` 待攻克关键瓶颈：在 `_begin_scoop` 起点即决定整条 `ScoopArc` 的前后错道 `dX` 而不做中段改轨，并抑制 2 号球在 `ScoopArc` 减速段的微空飘甩飞。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r026_formal_accept
```
