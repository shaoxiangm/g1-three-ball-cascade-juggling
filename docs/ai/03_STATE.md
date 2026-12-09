# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R025 · 带宽隔离接球、正则按抛记忆与事件级残差
- 上一轮结果：部分完成（代码提交 `eb62415`；L1 legacy 逐比特一致于 R018，L1 hardened 10/10；停用 50 Hz 逐帧 PPO，L2/L3 Mild 正式集均打破 `0/10` 僵局且 `R025-SoftBase` 将 L3 Mild 腕峰压至 60.8%，尚待解决交叉空中碰撞以达成全档稳定满步）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（并行与验收需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（10/10 满 500 步、0 掉球、0 碰撞、412 步级联）。
- `[已验证]` `l1_showcase (hardened)`：`R025-SoftBase` (`rec95`) 与 `R025 Final` (`tb_on_gentle`) 均保持 **10/10 满 500 步**、0/10 掉球、0/10 碰撞、410 / 410.0 级联、0/10 越限（腕峰分别 `38.7%` / `46.1%`）。

## 30 种子开发集（20–49）与正式十种子（100–109）现状

- `[已验证]` **`R025-SoftBase`**（[`selected_softbase.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/selected_softbase.json)）：
  - 开发 30 种子：`l2_mild` `4/30` (`411/64.6`)、`l3_vision_mild` `5/30` (`411/80.9`)、`l3_vision_moderate` `0/30` (`179/14.3`)。
  - 正式 10 种子：`l2_mild` **`2/10`** (`411/82.1`，`wf=92.3%`)；`l3_vision_mild` **`1/10`** (`411/47.9`，`0/10` 越限，**`wf=60.8%`**)；`l3_vision_moderate` `0/10` (`61/8.0`)；`l2_moderate` `0/10` (`91.2%` 腕峰)。
- `[已验证]` **`R025 Final`**（[`selected_r025_final.json`](file:///c:/Users/28105/Documents/CodingProjectmsx/Three-ball%20cascade%20juggling/results/g1_r025_compliant_event_learning/selected_r025_final.json)，叠加 Track A Damped RLS 与 Track B 对称事件残差）：
  - 开发 30 种子：`l2_mild` `4/30` (`411/72.8`)、`l3_vision_mild` **`8/30`** (`411/123.3`)、`l3_vision_moderate` `0/30` (`140/7.4`)。
  - 正式 10 种子：`l2_mild` **`2/10`** (`411/82.1`，掉球率降至 `30%`，`wf=89.7%`)；`l3_vision_mild` `0/10` (`294/29.4`，`0/10` 越限，`wf=84.7%`)；`l3_vision_moderate` `0/10` (**`83/11.3`**)；`l2_moderate` `0/10` (`40%` 掉球)。

## 复跑与验收

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r025_formal_accept
```
