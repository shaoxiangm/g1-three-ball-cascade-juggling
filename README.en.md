# Unitree G1 Three-Ball Cascade Juggling

[<kbd>简体中文</kbd>](./README.md) · **English**

A waist-locked Unitree G1 upper body juggles sand-filled balls using two Dex3-1 three-finger hands and MuJoCo's native contact dynamics. The controller combines ballistic trajectory prediction with six-degree-of-freedom Cartesian inverse kinematics. The training curriculum starts with single-arm juggling and progresses to two-arm handoffs. R018 established the noise-free showcase. R019–R030 added actuator and sensor perturbations, delayed vision, and a dynamic three-finger cradle before the `v2.0-sim2real` release in R030.

## Evaluation milestones

| Round | Configuration | Drop rate | Result |
|---|---|---:|---|
| [R010](docs/ai/rounds/R010_report.md) | Phase 1 learned policy | 0% | 10 consecutive qualified catches with a mean landing error of 0.72 cm |
| [R014](docs/ai/rounds/R014_report.md) | Phase 2 learned policy | 0% | 10/10 episodes reached the step limit, with an alternating catch rate of 89.8% |
| [R016](docs/ai/rounds/R016_report.md) | Phase 3 zero residual, `steady + ideal` | 10% | 9/10 episodes reached the step limit, with zero airborne collisions and a longest cascade of 449 steps |
| [R018](docs/ai/rounds/R018_report.md) | Phase 3 zero residual, `feeder + realistic` (`v1.0-showcase`) | 0% | 10/10 episodes reached the step limit, with zero airborne collisions and a 412-step cascade in every episode |
| [R030](docs/ai/rounds/R030_report.md) | Phase 3 `hardened + selected_v2_unified.json` (`v2.0-sim2real`) | 0%–50% across the four profiles listed here | A single configuration completed 500 steps on 10/10 `l1_showcase`, 2/10 `l2_mild`, 3/10 `l3_vision_mild`, and 2/10 `l3_vision_moderate` episodes |

Phase 3 evaluations use seeds 100–109 and a limit of 500 steps per episode. R016 applies an initial XY perturbation of ±0.30 mm per axis. R018 applies ±0.03 mm to the balls that start in the palms, with the feeder cup positioning the third ball. [Per-seed results](results/g1_r018_showcase/feeder_realistic.md)

R017 observed negative transfer from Phase 2 to Phase 3. After three million additional training steps, the best checkpoint completed 0/10 episodes. Eight episodes ended with a drop and two with an airborne collision, falling below the R016 zero-residual baseline. [R017 report](docs/ai/rounds/R017_report.md)

## Four-stage demos

| R010 · Single arm | R014 · Two-hand passes | R016 · Three-ball cascade | R030 · Cascade under noise |
| :---: | :---: | :---: | :---: |
| <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R010_phase1_single_arm.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R010_phase1_single_arm.gif" alt="R010 Single-arm, single-ball juggling" width="175"></a> | <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R014_phase2_alternating.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R014_phase2_alternating.gif" alt="R014 Alternating two-hand passes" width="175"></a> | <a href="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R016_phase3_steady_ideal.gif"><img src="https://raw.githubusercontent.com/shaoxiangm/g1-three-ball-cascade-juggling/v2.0-sim2real/results/figures_videos/R016_phase3_steady_ideal.gif" alt="R016 Three-ball cascade" width="175"></a> | <a href="results/g1_r030_v2_release/gifs/v2_unified_l3_vision_moderate_s100_full500_step500.gif"><img src="results/g1_r030_v2_release/gifs/v2_unified_l3_vision_moderate_s100_full500_step500.gif" alt="R030 Three-ball cascade under sensor and actuator noise" width="175"></a> |

The R030 GIF shows one successful v2.0 run under `L3 Vision Moderate`. Seed 100 completed all 500 steps. Select a GIF to open it at full size.

## Sim-to-real stress tests and `v2.0-sim2real` (R019–R030)

- **Stress-test baseline (R019/R020).** With the waist locked, the controller runs without ground-truth in-hand slip or hidden physical parameters. The tests inject motor torque and cogging fluctuations, communication delay, encoder bias and noise, and perturbations to the initial grip (`l2_mild` / `l2_moderate`). The noisy camera runs at 100 Hz with 16 ms latency in `l3_vision_mild` and at 60 Hz with 24 ms latency plus additional disturbances in `l3_vision_moderate`. Both vision profiles use a Kalman filter. The same disturbance level applies to all 14 Dex3-1 finger actuators through `L2Disturbance(..., include_fingers=True)`.
- **Controller changes (R021–R030).** R023 removed ground-truth slip feedback and introduced weighted damped inverse kinematics. R024 traced failures to `aim_lock` and dwell timing. R025 added second-order references, separated wrist control bandwidth, and introduced compliant catches with velocity matching. R027–R029 developed the dynamic three-finger cradle and jointly calibrated feedforward commands using the Jacobian. The unified configuration selects vision overrides using the sensor state available to the controller. [Unified configuration](results/g1_r030_v2_release/selected_v2_unified.json)

### `v2.0-sim2real` evaluation across five profiles and ten seeds (100–109)

| Stress profile | Completed 500 steps | Drop rate | Airborne collision rate | Longest / mean clean cascade | Median episode steps | Joint limit violations | Peak wrist torque as % of rated torque |
|---|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | **10/10** | 0% | 0% | 411 / 411.0 | 500.0 | 0/10 | 41.5% |
| `l2_mild` | **2/10** | 40% | 40% | 411 / 82.1 | 75.0 | 2/10 | 97.3% |
| `l3_vision_mild` | **3/10** | 20% | 50% | 410 / 123.0 | 77.5 | 0/10 | 61.0% |
| `l3_vision_moderate` | **2/10** | 50% | 30% | 411 / 93.5 | 79.5 | 1/10 | 98.9% |
| `l2_moderate` | 0/10 | 90% | 10% | 0 / 0.0 | 55.0 | 3/10 | 94.3% |

The release report and evaluation table contain the per-seed data and regression checks. [R030 release report (Chinese)](docs/ai/rounds/R030_report.md) · [v2.0 evaluation table](results/g1_r030_v2_release/formal_acceptance.md)

## Setup and reproduction

Run these commands from the repository root in Windows PowerShell with Python 3.13. For multithreaded or parallel runs, set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

```powershell
py -3.13 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& '.\.venv\Scripts\python.exe' -m experiments.smoke_all_phases
& '.\.venv\Scripts\python.exe' -m experiments.verify_throw_gate
& '.\.venv\Scripts\python.exe' -m experiments.r030_v2_release
```

## Demo and replay commands (`obs_lab_34` / `obs_front`)

### `v2.0-sim2real` unified configuration (`selected_v2_unified.json`, `obs_lab_34`)

Change `--episodes 1` to `--episodes 10` to replay the full evaluation seed set, 100–109.

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l1_showcase --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l2_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_mild --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
.\.venv\Scripts\python.exe -m src.eval --phase 3 --realism-level l3_vision_moderate --controller-mode hardened --recovery-config results\g1_r030_v2_release\selected_v2_unified.json --baseline zero --episodes 1 --camera obs_lab_34 --render
```

### `v1.0-showcase` with both camera views (`legacy`)

```powershell
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_lab_34 --render --episodes 1
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --startup-mode feeder --motor-profile realistic --baseline zero --camera obs_front --render --episodes 1
```

The `results/` directory contains experiment records in Markdown, CSV, and JSON. The best R010 and R014 checkpoints and their normalization files can be stored locally. Before publishing, run `python scripts/check_release.py` to scan the index and reachable history for credential patterns and files over 50 MB.

## License

The original project software and its accompanying technical documentation are licensed under the [MIT License](LICENSE). Third-party robot models, meshes, and derived material are covered by their respective upstream licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) for sources and license files.
