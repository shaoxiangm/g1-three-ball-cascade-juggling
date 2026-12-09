# R026 Formal 10-Seed (100-109) Acceptance Report

- `R026 Final`: `r026_ac_dt_dT_ret165`
- `R026 AntiColl-Only`: `r026_ac_dt_dT_ret165`
- L1 legacy R018 SHA-256 match: `True`
- L1 hardened (`R026 Final`): `10/10` full, drops `0/10`, collisions `0/10`, clean `410/410.0`, viol `0/10`, wrist peak `38.7%`

## Formal 10-Seed (100-109) Evolution Table

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| l2_mild | R025-SoftBase | 2/10 | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| l2_mild | R025 Final | 2/10 | 30% | 50% | 411 / 82.1 | 93.0 | 4/10 | 89.7% |
| l2_mild | **R026 Final (`r026_ac_dt_dT_ret165`)** | 2/10 | 30% | 50% | 411 / 82.2 | 92.0 | 4/10 | 92.3% |
| l3_vision_mild | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| l3_vision_mild | R025-SoftBase | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | 0/10 | 60.8% |
| l3_vision_mild | R025 Final | 0/10 | 30% | 70% | 294 / 29.4 | 76.5 | 0/10 | 84.7% |
| l3_vision_mild | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | 20% | 80% | 348 / 34.8 | 81.5 | 0/10 | 60.8% |
| l3_vision_moderate | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| l3_vision_moderate | R025-SoftBase | 0/10 | 70% | 30% | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| l3_vision_moderate | R025 Final | 0/10 | 70% | 30% | 83 / 11.3 | 87.5 | 5/10 | 97.7% |
| l3_vision_moderate | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | 70% | 30% | 58 / 9.7 | 103.5 | 5/10 | 98.2% |
| l2_moderate | R024 `dwell24_open` | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| l2_moderate | R025-SoftBase | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| l2_moderate | R025 Final | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| l2_moderate | **R026 Final (`r026_ac_dt_dT_ret165`)** | 0/10 | 60% | 40% | 0 / 0.0 | 49.5 | 3/10 | 94.2% |

## 30-Seed Dev (20-49) vs 10-Seed Formal (100-109) Generalization Check

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R025-SoftBase | 4/30 (13.3%) | 411 / 64.6 | 10/30 | 94.6% | 2/10 (20%) | 411 / 82.1 | 4/10 | 92.3% |
| l2_mild | R025 Final | 4/30 (13.3%) | 411 / 72.8 | 9/30 | 100.0% | 2/10 (20%) | 411 / 82.1 | 5/10 | 89.7% |
| l2_mild | R026 Final (`r026_ac_dt_dT_ret165`) | 8/30 (26.7%) | 414 / 123.9 | 11/30 | 94.6% | 2/10 (20%) | 411 / 82.2 | 5/10 | 92.3% |
| l3_vision_mild | R025-SoftBase | 5/30 (16.7%) | 411 / 80.9 | 14/30 | 93.5% | 1/10 (10%) | 411 / 47.9 | 7/10 | 60.8% |
| l3_vision_mild | R025 Final | 8/30 (26.7%) | 411 / 123.3 | 13/30 | 96.8% | 0/10 (0%) | 294 / 29.4 | 7/10 | 84.7% |
| l3_vision_mild | R026 Final (`r026_ac_dt_dT_ret165`) | 5/30 (16.7%) | 413 / 76.9 | 15/30 | 94.6% | 0/10 (0%) | 348 / 34.8 | 8/10 | 60.8% |
| l3_vision_moderate | R025-SoftBase | 0/30 (0.0%) | 179 / 14.3 | 16/30 | 96.8% | 0/10 (0%) | 61 / 8.0 | 3/10 | 98.2% |
| l3_vision_moderate | R025 Final | 0/30 (0.0%) | 140 / 7.4 | 17/30 | 95.4% | 0/10 (0%) | 83 / 11.3 | 3/10 | 97.7% |
| l3_vision_moderate | R026 Final (`r026_ac_dt_dT_ret165`) | 0/30 (0.0%) | 239 / 20.0 | 13/30 | 97.7% | 0/10 (0%) | 58 / 9.7 | 3/10 | 98.2% |
