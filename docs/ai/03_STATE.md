# 03_STATE.md — 当前状态

> 不超过一页（约 60 行）。只记当前状态，不写历史流水账。

- 最后更新：2026-12-09
- 当前轮次：R024 · 并行控制诊断筛选、课程噪声缩放与零初始化残差 PPO
- 上一轮结果：部分完成（代码提交 `1fda648`；`l1_showcase` legacy 逐比特回归通过，`l1_showcase` hardened 保持 10/10；L2/L3 零残差底座 `dwell24_open` 在正式种子 `100–109` 打破 `0/10` 僵局，RL 尚未泛化恢复满步级联）

## 环境与底座

- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（并行与 PPO 需设 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` `l1_showcase (legacy)`：逐比特一致于 R018 `v1.0-showcase`（10/10 满 500 步、0 掉球、0 碰撞、412 步级联）。
- `[已验证]` `l1_showcase (hardened, dwell24_open)`：10/10 满 500 步、0/10 掉球、0/10 碰撞、410 / 409.8 步级联、腕峰 `62.9%`、越限 `0/10`（`min_margin_rad = 0.16961`）。

## 正式十种子（100–109）与开发种子（30–39）现状

- `[已验证]` `dwell24_open` 零残差底座（禁用过早 `aim_lock` + `feeder_min_dwell=0.24` + `adaptive_opening`）：
  - `l2_mild`：**`1/10`** 满 500 步、最长/平均级联 **`410 / 41.0`**、中位 **`102.5`** 步（R023 0/10, 0 步）。
  - `l3_vision_mild`：`0/10` 满步、最长/平均级联 **`149 / 14.9`**、中位 **`90.0`** 步、腕峰 `92.5%`。
  - `l3_vision_moderate`：`0/10` 满步、最长/平均级联 **`43 / 4.3`**、中位 **`86.0`** 步。
- `[已验证]` 零初始化课程残差 PPO（权重未随 Git 跟踪，位于本地 `results/g1_r024_parallel_rl_recovery/`）：
  - 开发种子 `30–39` 最高：`l2_mild_b3` `1/10` 满步（407/40.7）；`l3_vision_mild_b3` `1/10` 满步（410/41.0）；`l3_vision_moderate_transfer` `0/10` 满步（70/13.1）。
  - 正式种子 `100–109` 全部 **`0/10`** 满步（`l2_mild` 24/2.4 级联、`l3_vision_mild` 18/1.8、`l3_vision_moderate` 0/0.0），尚未实现正式集泛化恢复。

## 复跑与回放

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m experiments.smoke_all_phases
.\.venv\Scripts\python.exe -m experiments.verify_throw_gate
.\.venv\Scripts\python.exe -m experiments.r024_formal_accept
```
