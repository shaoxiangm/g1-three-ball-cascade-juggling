部分完成。在冻结底座与 L1 回归完全保持的前提下，本轮定位了 L2/L3 腕力异常飙升与早段掉落的三个控制根因并筛选出零残差恢复底座 `dwell24_open`（正式 10 种子 `l2_mild` 打破 `0/10` 僵局达到 `1/10` 满 500 步、最长无碰撞级联 410 步），零初始化课程残差 PPO 在开发集 `30–39` 达到 `l3_vision_mild` `1/10` 满步（410 步级联），但在未见正式种子 `100–109` 上未实现稳定泛化恢复（`0/10` 满步）。

## 1. 基线与版本信息

- `[已验证]` 本轮开始时 HEAD：`0028b59`（`R023: report sensorless gate and noisy cascade outcomes`）。
- `[已验证]` 本轮冻结代码提交：`1fda648`（`1fda6482d9d347a9916bb2481ea4d9753bb6e638`，`R024: curriculum scaler, recovery base, and zero-init residual PPO`）。
- `[已验证]` 运行环境：Windows 11 + `.venv\Scripts\python.exe`（设置 `$env:OMP_NUM_THREADS='1'` 与 `$env:MKL_NUM_THREADS='1'`）。
- `[已验证]` 冻结防作弊与门禁基线：未调小 `l2_mild` / `l2_moderate` / `l3_vision_mild` / `l3_vision_moderate` 任何扰动幅值；L3 未读取球体真值，L2 未读取隐藏物理漂移参数；所有开发筛选与 RL 选型严格限定在独立开发种子 `30–39`，最终冻结代码与权重后仅在正式种子 `100–109` 运行一次正式验收。

---

## 2. 阶段 A：单开关诊断、根因定位与控制底座筛选（开发种子 `30–39`）

### 2.1 单开关诊断与关键根因

通过 `experiments/r024_track1_diagnose.py` 在开发种子 `30–39` 上对 `L1 hardened` 进行逐项扰动开关剥离（结果存于 `results/g1_r024_parallel_rl_recovery/track1_single_switch_dev.json`）：

1. `[已验证]` **`L1 hardened` 本身健康，R023 的 `_configure_noisy_control` 默认参数单独开启即打崩 L1**：
   - `l1_hardened_base`：`10/10` 满 500 步、409/408.5 步无碰撞级联、腕峰力矩 `62.8%`、`0/10` 越限（`min_margin_rad = 0.1694`）。
   - `l1_plus_r023_l2_ctrl_only`（零随机噪声、仅启用 R023 L2 控制分支）：`0/10` 满步、中位存活 `62.0` 步、腕峰力矩飙升至 **`87.4%`**。
   - `l1_plus_r023_l3_ctrl_only`（零随机噪声、仅启用 R023 L3 控制分支）：`0/10` 满步、中位存活 `78.5` 步、腕峰力矩飙升至 **`87.9%`**、`1/10` 越限。
   - 仅开启 L3 编码器噪声（`l1_plus_l3_enc_noise_only`）时，腕峰仅 `35.8%` 且仍可达 `4/10` 满步；而在笛卡尔 PD 内附加一阶滤波 `velocity_filter_tau=0.004/0.012`（`l1_plus_l3_enc_noise_tau4/tau12`）反而加剧滞后，退化为 `0/10` 满步（`tau12` 腕峰升至 `91.3%`）。
   - 仅开启相机卡尔曼（`l1_plus_cam_kalman_only`）时，`0/10` 满步、7/10 空中碰撞、腕峰 `92.0%`。
   - 对 `l2_mild` 单开真实物理开关拆解显示：单开 `torque`（`l2_mild_eff_torque`）仍有 `3/10` 满步与 `122.5` 步平均级联；`delay`、`encoder`、`physics` 分别把中位步数压低至 `79.5`、`97.0`、`57.5` 并伴随 `94.5%–99.1%` 腕峰与 `2/10` 关节越限。
2. `[已验证]` **L3 根因 #2（过早 `aim_lock` 瞄准锁死）**：`terminal_lock` 在 `eta < 0.070 s` 时过早锁定目标 XY，在零噪声零延迟（`alpha=0.0`）下也会导致第 76 步空中碰撞；关闭 `aim_lock`（`aim_lock_window = 0.0`）后 `alpha=0.0` L3 立即恢复至 500 步满步与 409 步级联。
3. `[已验证]` **L3 根因 #3（开局供球驻留时间被视觉延迟压缩）**：L3 延迟视觉使 2 号球预测落点提前约 `83 ms`，把 `ScoopArc` 滞留时间压扁至 `195 ms` 导致侧甩掉球；将 `feeder_min_dwell` 提升至 `0.24 s` 并开启 `adaptive_opening=True` 后在零噪声 L3 与 L1 上保持 `10/10` 满步。

### 2.2 并行候选底座门控选优

在开发种子 `30–39` 上经 `stage_a_results.json`、`refined_base_results.json` 与 `stage_a2_results.json` 多轮筛选，只有 **`dwell24_open`** 通过门控条件（保留 L1 `10/10` 满步、0 掉球、0 碰撞且改善 L2/L3 开发表现），配置文件写入 `results/g1_r024_parallel_rl_recovery/selected_base_config.json`：

```json
{
  "name": "dwell24_open",
  "config": {
    "use_l1_base": true,
    "aim_lock_window": 0.0,
    "feeder_min_dwell": 0.24,
    "adaptive_opening": true
  }
}
```

- `[已验证]` `dwell24_open` 在开发种子 `30–39` 上的成绩（`stage_a2_results.json`）：
  - `l1_showcase`：`10/10` 满步，409 / 408.5 步无碰撞级联，腕峰 `62.8%`，`0/10` 越限。
  - `l2_mild`：`0/10` 满步，最长/平均级联 `45 / 6.1` 步，中位 `87.0` 步，腕峰 `95.1%`。
  - `l3_vision_mild`：`0/10` 满步，中位 `76.0` 步，腕峰 `89.7%`。
  - `l3_vision_moderate`：`0/10` 满步，中位 `85.5` 步，腕峰 `91.9%`。

---

## 3. 阶段 B：课程噪声包装与零初始化残差 PPO（开发种子 `30–39`）

### 3.1 实现结构（`1fda648`）

- `[已验证]` 连续课程缩放器（`alpha ∈ [0.0, 1.0]`，`alpha = 1.0` 逐参数等于原始全幅扰动）：
  - `src/controllers/realism.py`：`scale_l2_settings()`，加入 `delay_prob` 以连续缩放通信延迟。
  - `src/control/ball_estimator.py`：`scale_vision_settings()`，支持对相机延迟、噪声、丢帧与量化网格做连续课程插值。
  - `src/controllers/cascade_controller.py` / `src/envs/juggling_env.py`：提供 `set_curriculum_alpha()`、二阶参考轨迹/腕部滤波、触觉柔顺接球阻尼、晚段自适应死区与 `dwell24_open` 参数注入。
- `[已验证]` 零初始化残差 PPO（`src/train_r024.py`）：
  - 严格从零初始化策略输出层（禁止加载 R014/Phase 1/2 权重与 `vec_normalize.pkl`），仅面向 `l3_vision_moderate` 使用了同为 Phase 3 坐标系下训练出的 `ppo_l3_vision_mild_b3/best_model.zip` 做课程迁移延续。
  - 6 维末端残差硬限幅 `±0.05 m`，`ResidualShapingWrapper` 加入对称掉球惩罚 `-5.0`（防止 R017 式早掉球刷分）、存活奖励 `+0.03`、L2 动作罚项 `2.0` 与动作差分平滑罚项 `5.0`。
  - 超参（`b3` 稳健组）：`n_envs=4`、`n_steps=500`、`batch_size=80`、`lr: 2.5e-5 -> 3e-6`、`clip_range=0.08`、`target_kl=0.012`、`weight_scale=0.0`、`log_std_init=-7.957577`、开发种子 `30–39` 每 `50,000` 步以 `alpha=1.0` 与当前阶段 `alpha` 双评估保存 `best_model.zip` 及配套 `vec_normalize.pkl`。

### 3.2 开发种子 `30–39` 选型结果（`selected_models.json`）

| 扰动级别 | 选中模型目录 | 选中步数 | 开发集 `alpha=1.0`（`30–39`）表现 |
|---|---|---:|---|
| `l2_mild` | `results/g1_r024_parallel_rl_recovery/ppo_l2_mild_b3` | 50,000 | `1/10` 满步，最长/平均级联 `407 / 40.7`，中位 `88.5` 步，mean catches `3.6` |
| `l3_vision_mild` | `results/g1_r024_parallel_rl_recovery/ppo_l3_vision_mild_b3` | 200,000 | `1/10` 满步，`0/10` 碰撞，最长/平均级联 `410 / 41.0`，中位 `85.0` 步，mean catches `4.1` |
| `l3_vision_moderate` | `results/g1_r024_parallel_rl_recovery/ppo_l3_vision_moderate_transfer` | 550,000（续训自 `l3_vision_mild_b3`） | `0/10` 满步，最长/平均级联 `70 / 13.1`，中位 `81.5` 步，mean catches `2.4` |

---

## 4. 正式十种子（`100–109`）回归与噪声验收（在 `1fda648` 上验证）

### 4.1 回归守护

- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.smoke_all_phases`：PASS（三阶段冒烟全部通过）。
- `[已验证]` `.\.venv\Scripts\python.exe -m experiments.verify_throw_gate`：`Legacy matches R018: True`，`complete sensorless gate: True`。
- `[已验证]` `l1_showcase (legacy)` 与 R018 输出逐比特 SHA-256 一致（`True`）。
- `[已验证]` `l1_showcase (hardened, dwell24_open)` 10 种子（`100–109`）：**`10/10` 满 500 步**、掉球 `0/10`、空中碰撞 `0/10`、最长/平均无碰撞级联 **`410 / 409.8`** 步、中位存活 `500.0` 步、腕峰力矩 **`62.9%`**、越限 `0/10`（`min_margin_rad = 0.16961`）。

### 4.2 核心演进对比表（正式种子 `100–109`，每局 500 步）

来源：`.\.venv\Scripts\python.exe -m experiments.r024_formal_accept`（输出于 `results/g1_r024_parallel_rl_recovery/formal_acceptance.md` 与 `formal_acceptance.json`）。

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R019 legacy | 0/10 | 10% | 90% | 0 / 0.0 | 38.5 | 0/10 | 88.6% |
| l2_mild | R023 hardened | 0/10 | 80% | 20% | 0 / 0.0 | 59.5 | 0/10 | 97.3% |
| l2_mild | R024 `dwell24_open` (zero-res) | **1/10** | 80% | 10% | **410 / 41.0** | **102.5** | 2/10 | 96.3% |
| l2_mild | R024 Zero-Init Residual PPO (`b3`) | 0/10 | 90% | 10% | 24 / 2.4 | 80.0 | 3/10 | 96.0% |
| l3_vision_mild | R020 legacy | 0/10 | 90% | 10% | 0 / 0.0 | 64.5 | 9/10 | 93.3% |
| l3_vision_mild | R023 hardened | 0/10 | 90% | 10% | 0 / 0.0 | 74.0 | 1/10 | 92.8% |
| l3_vision_mild | R024 `dwell24_open` (zero-res) | 0/10 | 90% | 20% | **149 / 14.9** | **90.0** | 1/10 | **92.5%** |
| l3_vision_mild | R024 Zero-Init Residual PPO (`b3`) | 0/10 | 90% | 10% | 18 / 1.8 | 86.0 | 3/10 | 95.9% |
| l3_vision_moderate | R020 legacy | 0/10 | 100% | 0% | 0 / 0.0 | 59.5 | 10/10 | 99.6% |
| l3_vision_moderate | R023 hardened | 0/10 | 70% | 30% | 0 / 0.0 | 66.0 | 3/10 | **91.7%** |
| l3_vision_moderate | R024 `dwell24_open` (zero-res) | 0/10 | **60%** | 40% | **43 / 4.3** | **86.0** | 2/10 | 95.2% |
| l3_vision_moderate | R024 Zero-Init Residual PPO (`transfer`) | 0/10 | 70% | 30% | 0 / 0.0 | 79.5 | 2/10 | 98.8% |
| l2_moderate | R019 legacy | 0/10 | 70% | 30% | 0 / 0.0 | 47.0 | 7/10 | **92.2%** |
| l2_moderate | R023 hardened | 0/10 | 100% | 0% | 0 / 0.0 | 50.0 | 1/10 | 95.1% |
| l2_moderate | R024 `dwell24_open` (zero-res) | 0/10 | **40%** | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| l2_moderate | R024 Zero-Init Residual PPO (`b3` 跨级验证) | 0/10 | 70% | 30% | 0 / 0.0 | **53.5** | 2/10 | 96.0% |

### 4.3 结果分析

1. `[已验证]` **纯控制底座突破 `0/10` 僵局**：`dwell24_open` 零残差底座首次在未见正式种子 `100–109` 上跑出受扰动 500 步全满局（`l2_mild` `seed=103` 完成 500 步、410 步无碰撞级联），并把 `l3_vision_mild` 最长无碰撞级联从 `0` 提升至 `149` 步、`l3_vision_moderate` 从 `0` 提升至 `43` 步，且中位步数在三档均优于 R019/R020 与 R023。
2. `[已验证]` **残差 PPO 开发集与正式集表现分化**：尽管 `ppo_l2_mild_b3`（`50k`）与 `ppo_l3_vision_mild_b3`（`200k`）在开发种子 `30–39` 上均曾达成 `1/10` 满 500 步（407 / 410 步级联），但在未见正式种子 `100–109` 上未保持稳定优势，总体劣于 `dwell24_open` 零残差底座且腕力峰值仍然偏高（`95.9%–98.8%`）。
3. `[推断]` **瓶颈归因**：主要瓶颈在于 (a) 高频随机机电/编码器/相机噪声下，单靠末端位置残差 `±0.05 m` 难以在不放大腕部扭矩的前提下吸收瞬间碰撞冲击；(b) R024 验证阶段 `50k` / `200k` 最优权重在部分随机种子上收益主要来自早期少量轨迹偶然跨过第 1–2 次交接，跨种子泛化样本密度不足（大部分轨迹在 70–100 步即终止）。

---

## 5. `obs_lab_34` 机位 `--render` 对比回放命令（已在 `--episodes 1` 无渲染模式下验证退出码 0）

在仓库根目录 PowerShell 下运行（先看零残差 `dwell24_open` 底座，再看残差 PPO 模型）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# l2_mild 对比（零残差底座 vs Zero-Init Residual PPO）
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --model-path results\g1_r024_parallel_rl_recovery\ppo_l2_mild_b3\best_model.zip --vec-normalize-path results\g1_r024_parallel_rl_recovery\ppo_l2_mild_b3\vec_normalize.pkl --episodes 3 --camera obs_lab_34 --render

# l3_vision_mild 对比（零残差底座 vs Zero-Init Residual PPO）
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --model-path results\g1_r024_parallel_rl_recovery\ppo_l3_vision_mild_b3\best_model.zip --vec-normalize-path results\g1_r024_parallel_rl_recovery\ppo_l3_vision_mild_b3\vec_normalize.pkl --episodes 3 --camera obs_lab_34 --render

# l3_vision_moderate 对比（零残差底座 vs Zero-Init Residual PPO）
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --baseline zero --episodes 3 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r024_parallel_rl_recovery\selected_base_config.json --model-path results\g1_r024_parallel_rl_recovery\ppo_l3_vision_moderate_transfer\best_model.zip --vec-normalize-path results\g1_r024_parallel_rl_recovery\ppo_l3_vision_moderate_transfer\vec_normalize.pkl --episodes 3 --camera obs_lab_34 --render
```

---

## 6. 待决问题与下一步建议

1. `[推断]` **动作空间从纯粹笛卡尔 XY/Z 残差扩展到接球姿态/节拍微调与腕部导纳调参**：在保证 `L1 hardened` 不退化的前提下，后续 RL 若要进一步抬高正式集通过率，需要把末端残差与抛接时序/腕部柔顺阻尼耦合（当前腕峰力矩在 `l2_mild`/`l3_vision_mild` 仍高达 `92.5%–96.3%`）。
2. `[假设]` **扩大并行环境与从成功状态（`alpha=0.25–0.5`）做重放过滤**：若继续推进残差 RL，建议将更多采样预算分配在能走通前 200 步以上交接的 `alpha` 区间，结合动作空间平滑与多随机种子同步评估门控，防止早期偶然 `best_model` 过拟合少数开发种子。
