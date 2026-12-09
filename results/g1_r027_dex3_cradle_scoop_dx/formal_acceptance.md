# R027 Formal 10-Seed (100-109) Acceptance Report

- `R027 Final`: `r027_combo_clone_r026`
- `R027 FingerCradle Only`: `r027_fc_clone`
- L1 legacy R018 SHA-256 match: `True`
- L1 hardened (`R027 Final`): `10/10` full, drops `0/10`, collisions `0/10`, clean `411/411.0`, viol `0/10`, wrist peak `38.5%`

## Formal 10-Seed (100-109) Evolution Table

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| l2_mild | R025-SoftBase | 2/10 | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| l2_mild | R026 Final | 2/10 | 30% | 50% | 411 / 82.2 | 92.0 | 4/10 | 92.3% |
| l2_mild | R027 FingerCradle Only (`r027_fc_clone`) | 0/10 | 80% | 20% | 56 / 10.2 | 96.0 | 1/10 | 89.5% |
| l2_mild | **R027 Final (`r027_combo_clone_r026`)** | 1/10 | 50% | 40% | 413 / 43.6 | 93.0 | 1/10 | 89.5% |
| l3_vision_mild | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| l3_vision_mild | R025-SoftBase | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | 0/10 | 60.8% |
| l3_vision_mild | R026 Final | 0/10 | 20% | 80% | 348 / 34.8 | 81.5 | 0/10 | 60.8% |
| l3_vision_mild | R027 FingerCradle Only (`r027_fc_clone`) | 3/10 | 10% | 60% | 411 / 123.1 | 76.0 | 0/10 | 57.8% |
| l3_vision_mild | **R027 Final (`r027_combo_clone_r026`)** | 2/10 | 20% | 60% | 411 / 116.8 | 84.5 | 0/10 | 62.8% |
| l3_vision_moderate | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| l3_vision_moderate | R025-SoftBase | 0/10 | 70% | 30% | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| l3_vision_moderate | R026 Final | 0/10 | 70% | 30% | 58 / 9.7 | 103.5 | 5/10 | 98.2% |
| l3_vision_moderate | R027 FingerCradle Only (`r027_fc_clone`) | 0/10 | 70% | 30% | 69 / 10.8 | 92.5 | 4/10 | 96.8% |
| l3_vision_moderate | **R027 Final (`r027_combo_clone_r026`)** | 0/10 | 60% | 40% | 39 / 6.2 | 89.5 | 6/10 | 98.7% |
| l2_moderate | R024 `dwell24_open` | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| l2_moderate | R025-SoftBase | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| l2_moderate | R026 Final | 0/10 | 60% | 40% | 0 / 0.0 | 49.5 | 3/10 | 94.2% |
| l2_moderate | R027 FingerCradle Only (`r027_fc_clone`) | 0/10 | 80% | 20% | 0 / 0.0 | 56.5 | 5/10 | 95.0% |
| l2_moderate | **R027 Final (`r027_combo_clone_r026`)** | 0/10 | 70% | 30% | 0 / 0.0 | 54.0 | 4/10 | 92.7% |

## 30-Seed Dev (20-49) vs 10-Seed Formal (100-109) Generalization Check

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R025-SoftBase | 4/30 (13.3%) | 411 / 64.6 | 10/30 | 94.6% | 2/10 (20%) | 411 / 82.1 | 4/10 | 92.3% |
| l2_mild | R026 Final | 8/30 (26.7%) | 414 / 123.9 | 11/30 | 94.6% | 2/10 (20%) | 411 / 82.2 | 5/10 | 92.3% |
| l2_mild | R027 FC Only (`r027_fc_clone`) | 7/30 (23.3%) | 411 / 107.4 | 8/30 | 92.6% | 0/10 (0%) | 56 / 10.2 | 2/10 | 89.5% |
| l2_mild | R027 Final (`r027_combo_clone_r026`) | 9/30 (30.0%) | 413 / 125.2 | 10/30 | 92.6% | 1/10 (10%) | 413 / 43.6 | 4/10 | 89.5% |
| l3_vision_mild | R025-SoftBase | 5/30 (16.7%) | 411 / 80.9 | 14/30 | 93.5% | 1/10 (10%) | 411 / 47.9 | 7/10 | 60.8% |
| l3_vision_mild | R026 Final | 5/30 (16.7%) | 413 / 76.9 | 15/30 | 94.6% | 0/10 (0%) | 348 / 34.8 | 8/10 | 60.8% |
| l3_vision_mild | R027 FC Only (`r027_fc_clone`) | 6/30 (20.0%) | 411 / 96.3 | 11/30 | 98.0% | 3/10 (30%) | 411 / 123.1 | 6/10 | 57.8% |
| l3_vision_mild | R027 Final (`r027_combo_clone_r026`) | 7/30 (23.3%) | 413 / 127.5 | 10/30 | 96.2% | 2/10 (20%) | 411 / 116.8 | 6/10 | 62.8% |
| l3_vision_moderate | R025-SoftBase | 0/30 (0.0%) | 179 / 14.3 | 16/30 | 96.8% | 0/10 (0%) | 61 / 8.0 | 3/10 | 98.2% |
| l3_vision_moderate | R026 Final | 0/30 (0.0%) | 239 / 20.0 | 13/30 | 97.7% | 0/10 (0%) | 58 / 9.7 | 3/10 | 98.2% |
| l3_vision_moderate | R027 FC Only (`r027_fc_clone`) | 0/30 (0.0%) | 194 / 12.2 | 14/30 | 96.7% | 0/10 (0%) | 69 / 10.8 | 3/10 | 96.8% |
| l3_vision_moderate | R027 Final (`r027_combo_clone_r026`) | 0/30 (0.0%) | 194 / 8.9 | 16/30 | 97.5% | 0/10 (0%) | 39 / 6.2 | 4/10 | 98.7% |
