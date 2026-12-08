# R022 paired Phase 3 zero-residual results

| Level | Version | Full | Drop | Air collision | Stops | Longest / mean clean | Median steps | Limit events / affected episodes | Wrist saturation events | Worst margin (rad) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| l1_showcase | R019 legacy | 10/10 | 0% | 0% | 0 | 412 / 412.0 | 500 | 143 / 10 | 0 | -0.04172 |
| l1_showcase | R021 hardened | 10/10 | 0% | 0% | 0 | 410 / 409.1 | 500 | 0 / 0 | 0 | 0.03749 |
| l1_showcase | R022 hardened | 10/10 | 0% | 0% | 0 | 409 / 409.0 | 500 | 0 / 0 | 0 | 0.17157 |
| l2_mild | R019 legacy | 0/10 | 10% | 90% | 0 | 0 / 0.0 | 38.5 | 0 / 0 | 0 | 0.08552 |
| l2_mild | R021 hardened | 0/10 | 0% | 40% | 6 | 0 / 0.0 | 44 | 0 / 0 | 0 | 0.03700 |
| l2_mild | R022 hardened | 0/10 | 90% | 10% | 0 | 0 / 0.0 | 59 | 0 / 0 | 0 | 0.19856 |
| l2_moderate | R019 legacy | 0/10 | 70% | 30% | 0 | 0 / 0.0 | 47 | 12 / 7 | 0 | -0.17902 |
| l2_moderate | R021 hardened | 0/10 | 0% | 20% | 8 | 0 / 0.0 | 29.5 | 0 / 0 | 0 | 0.02200 |
| l2_moderate | R022 hardened | 0/10 | 90% | 10% | 0 | 0 / 0.0 | 50.5 | 2 / 2 | 0 | -0.07300 |
| l3_vision_mild | R020 legacy | 0/10 | 90% | 10% | 0 | 0 / 0.0 | 64.5 | 15 / 9 | 0 | -0.15256 |
| l3_vision_mild | R021 hardened | 0/10 | 50% | 0% | 5 | 0 / 0.0 | 67 | 0 / 0 | 0 | 0.05938 |
| l3_vision_mild | R022 hardened | 0/10 | 100% | 0% | 0 | 0 / 0.0 | 66.5 | 1 / 1 | 0 | -0.03933 |
| l3_vision_moderate | R020 legacy | 0/10 | 100% | 0% | 0 | 0 / 0.0 | 59.5 | 34 / 10 | 0 | -0.23154 |
| l3_vision_moderate | R021 hardened | 0/10 | 30% | 10% | 6 | 0 / 0.0 | 60 | 0 / 0 | 0 | 0.03561 |
| l3_vision_moderate | R022 hardened | 0/10 | 70% | 30% | 0 | 0 / 0.0 | 59 | 1 / 1 | 0 | -0.08319 |

All current legacy replays match R021 SHA-256 traces, and L1 also matches R018 directly.

## L1 minimum airborne center spacing in first 1.5 s

- R019 legacy: 106.57 mm
- R021 hardened: 120.63 mm
- R022 hardened: 120.63 mm

## L2 Mild first 1.5 s pair distances (mm)

| Version | 0–1 | 1–2 | 0–2 |
|---|---:|---:|---:|
| R019 legacy | 64.50 | 81.19 | 58.74 |
| R021 hardened | 61.06 | 67.56 | 62.37 |
| R022 hardened | 65.29 | 106.33 | 128.43 |

R022 hardened L1 gates: {'full': True, 'zero_drop': True, 'zero_collision': True, 'first_spacing': True, 'joint_margin': True}
