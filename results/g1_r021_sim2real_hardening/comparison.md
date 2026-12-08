# R021 paired zero-residual comparison

| Level | Controller | Full | Drops | Air collisions | Safety stops | Longest clean | Mean clean | Median steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l1_showcase | legacy | 10/10 | 0% | 0% | 0/10 | 412 | 412.0 | 500 |
| l1_showcase | hardened | 10/10 | 0% | 0% | 0/10 | 410 | 409.1 | 500 |
| l2_mild | legacy | 0/10 | 10% | 90% | 0/10 | 0 | 0.0 | 38.5 |
| l2_mild | hardened | 0/10 | 0% | 40% | 6/10 | 0 | 0.0 | 44 |
| l2_moderate | legacy | 0/10 | 70% | 30% | 0/10 | 0 | 0.0 | 47 |
| l2_moderate | hardened | 0/10 | 0% | 20% | 8/10 | 0 | 0.0 | 29.5 |
| l3_vision_mild | legacy | 0/10 | 90% | 10% | 0/10 | 0 | 0.0 | 64.5 |
| l3_vision_mild | hardened | 0/10 | 50% | 0% | 5/10 | 0 | 0.0 | 67 |
| l3_vision_moderate | legacy | 0/10 | 100% | 0% | 0/10 | 0 | 0.0 | 59.5 |
| l3_vision_moderate | hardened | 0/10 | 30% | 10% | 6/10 | 0 | 0.0 | 60 |

## L1 substep safety

| Mode | Minimum airborne centers (mm) | Worst joint margin (rad) | Peak rated wrist torque | Saturated substeps |
|---|---:|---:|---:|---:|
| legacy | 106.57 | -0.04172 | 61.5% | 0 |
| hardened | 120.63 | 0.03749 | 68.8% | 0 |

## Hardened noisy substep safety

| Level | Worst margin (rad) | Violating episodes | Peak rated wrist torque | Saturated episodes |
|---|---:|---:|---:|---:|
| l2_mild | 0.03700 | 0/10 | 91.8% | 0/10 |
| l2_moderate | 0.02200 | 0/10 | 92.6% | 0/10 |
| l3_vision_mild | 0.05938 | 0/10 | 92.1% | 0/10 |
| l3_vision_moderate | 0.03561 | 0/10 | 91.1% | 0/10 |

Legacy Substep diagnostics: [diagnostics.json](diagnostics.json).
All paired rows and hardened substep traces: [comparison.json](comparison.json).
