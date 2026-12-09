# R025 Formal 10-Seed (100-109) Acceptance Report

- `R025-SoftBase`: `rec95`
- `R025 Final`: `tb_on_gentle` (Stage 1 + Track A `rls_gentle` + Track B symmetric event residuals)
- L1 legacy R018 SHA-256 match: `True`
- L1 hardened (R025-SoftBase): `10/10` full, drops `0/10`, collisions `0/10`, clean `410/410.0`, viol `0/10`, wrist peak `38.7%`
- L1 hardened (R025 Final): `10/10` full, drops `0/10`, collisions `0/10`, clean `410/410.0`, viol `0/10`, wrist peak `46.1%`

## Formal 10-Seed (100-109) Evolution Table

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R019 legacy | 0/10 | 10% | 90% | 0 / 0.0 | 38.5 | 0/10 | 88.6% |
| l2_mild | R023 hardened | 0/10 | 80% | 20% | 0 / 0.0 | 59.5 | 0/10 | 97.3% |
| l2_mild | R024 `dwell24_open` | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| l2_mild | R024 Zero-Init PPO | 0/10 | 90% | 10% | 24 / 2.4 | 80.0 | 3/10 | 96.0% |
| l2_mild | **R025-SoftBase (Stage 1)** | 2/10 | 40% | 40% | 411 / 82.1 | 92.0 | 4/10 | 92.3% |
| l2_mild | **R025 Final (Stage 1+A+B)** | 2/10 | 30% | 50% | 411 / 82.1 | 93.0 | 4/10 | 89.7% |
| l3_vision_mild | R020 legacy | 0/10 | 90% | 10% | 0 / 0.0 | 64.5 | 9/10 | 93.3% |
| l3_vision_mild | R023 hardened | 0/10 | 90% | 10% | 0 / 0.0 | 74.0 | 1/10 | 92.8% |
| l3_vision_mild | R024 `dwell24_open` | 0/10 | 90% | 20% | 149 / 14.9 | 90.0 | 1/10 | 92.5% |
| l3_vision_mild | R024 Zero-Init PPO | 0/10 | 90% | 10% | 18 / 1.8 | 86.0 | 3/10 | 95.9% |
| l3_vision_mild | **R025-SoftBase (Stage 1)** | 1/10 | 20% | 70% | 411 / 47.9 | 76.0 | 0/10 | 60.8% |
| l3_vision_mild | **R025 Final (Stage 1+A+B)** | 0/10 | 30% | 70% | 294 / 29.4 | 76.5 | 0/10 | 84.7% |
| l3_vision_moderate | R020 legacy | 0/10 | 100% | 0% | 0 / 0.0 | 59.5 | 10/10 | 99.6% |
| l3_vision_moderate | R023 hardened | 0/10 | 70% | 30% | 0 / 0.0 | 66.0 | 3/10 | 91.7% |
| l3_vision_moderate | R024 `dwell24_open` | 0/10 | 60% | 40% | 43 / 4.3 | 86.0 | 2/10 | 95.2% |
| l3_vision_moderate | R024 Zero-Init PPO | 0/10 | 70% | 30% | 0 / 0.0 | 79.5 | 2/10 | 98.8% |
| l3_vision_moderate | **R025-SoftBase (Stage 1)** | 0/10 | 70% | 30% | 61 / 8.0 | 98.0 | 4/10 | 98.2% |
| l3_vision_moderate | **R025 Final (Stage 1+A+B)** | 0/10 | 70% | 30% | 83 / 11.3 | 87.5 | 5/10 | 97.7% |
| l2_moderate | R019 legacy | 0/10 | 70% | 30% | 0 / 0.0 | 47.0 | 7/10 | 92.2% |
| l2_moderate | R023 hardened | 0/10 | 100% | 0% | 0 / 0.0 | 50.0 | 1/10 | 95.1% |
| l2_moderate | R024 `dwell24_open` | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| l2_moderate | R024 Zero-Init PPO | 0/10 | 70% | 30% | 0 / 0.0 | 53.5 | 2/10 | 96.0% |
| l2_moderate | **R025-SoftBase (Stage 1)** | 0/10 | 50% | 50% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |
| l2_moderate | **R025 Final (Stage 1+A+B)** | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 91.2% |

## 30-Seed Dev (20-49) vs 10-Seed Formal (100-109) Generalization Check

| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Mean/Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Max WF |
|---|---|---:|---:|---:|---:|---:|---:|
| l2_mild | R024 `dwell24_open` | 0/30 (0.0%) | 263 / 17.3 | 83.8% / 100.0% | 1/10 (10%) | 410 / 41.0 | 96.3% |
| l2_mild | R025-SoftBase | 4/30 (13.3%) | 411 / 64.6 | 62.2% / 94.6% | 2/10 (20%) | 411 / 82.1 | 92.3% |
| l2_mild | R025 Final | 4/30 (13.3%) | 411 / 72.8 | 66.4% / 100.0% | 2/10 (20%) | 411 / 82.1 | 89.7% |
| l3_vision_mild | R024 `dwell24_open` | 2/30 (6.7%) | 411 / 27.4 | 77.4% / 92.6% | 0/10 (0%) | 149 / 14.9 | 92.5% |
| l3_vision_mild | R025-SoftBase | 5/30 (16.7%) | 411 / 80.9 | 59.0% / 93.5% | 1/10 (10%) | 411 / 47.9 | 60.8% |
| l3_vision_mild | R025 Final | 8/30 (26.7%) | 411 / 123.3 | 59.8% / 96.8% | 0/10 (0%) | 294 / 29.4 | 84.7% |
| l3_vision_moderate | R024 `dwell24_open` | 0/30 (0.0%) | 54 / 4.4 | 80.1% / 98.0% | 0/10 (0%) | 43 / 4.3 | 95.2% |
| l3_vision_moderate | R025-SoftBase | 0/30 (0.0%) | 179 / 14.3 | 61.0% / 96.8% | 0/10 (0%) | 61 / 8.0 | 98.2% |
| l3_vision_moderate | R025 Final | 0/30 (0.0%) | 140 / 7.4 | 63.3% / 95.4% | 0/10 (0%) | 83 / 11.3 | 97.7% |
