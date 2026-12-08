# R021 paired zero-residual comparison

| Level | Controller | Full | Drops | Air collisions | Longest clean | Mean clean | Median steps |
|---|---|---:|---:|---:|---:|---:|---:|
| l1_showcase | legacy | 10/10 | 0% | 0% | 412 | 412.0 | 500 |
| l1_showcase | hardened | 6/10 | 40% | 0% | 410 | 246.0 | 500 |
| l2_mild | legacy | 0/10 | 10% | 90% | 0 | 0.0 | 38.5 |
| l2_mild | hardened | 0/10 | 50% | 50% | 0 | 0.0 | 59 |
| l2_moderate | legacy | 0/10 | 70% | 30% | 0 | 0.0 | 47 |
| l2_moderate | hardened | 0/10 | 70% | 30% | 0 | 0.0 | 39.5 |
| l3_vision_mild | legacy | 0/10 | 90% | 10% | 0 | 0.0 | 64.5 |
| l3_vision_mild | hardened | 0/10 | 100% | 0% | 0 | 0.0 | 79 |
| l3_vision_moderate | legacy | 0/10 | 100% | 0% | 0 | 0.0 | 59.5 |
| l3_vision_moderate | hardened | 0/10 | 90% | 10% | 0 | 0.0 | 62 |

## L1 substep safety

| Mode | Minimum airborne centers (mm) | Worst joint margin (rad) | Peak rated wrist torque | Saturated substeps |
|---|---:|---:|---:|---:|
| legacy | 106.57 | -0.04172 | 61.5% | 0 |
| hardened | 117.07 | -0.16879 | 96.6% | 0 |

Legacy Substep diagnostics: [diagnostics.json](diagnostics.json).
All paired rows and hardened substep traces: [comparison.json](comparison.json).
