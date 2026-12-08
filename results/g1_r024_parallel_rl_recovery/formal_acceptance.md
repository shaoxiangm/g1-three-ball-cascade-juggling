# R024 Formal 10-Seed (100-109) Acceptance Report

- Base controller: `dwell24_open`
- L1 legacy R018 SHA-256 match: `True`
- L1 hardened (dwell24_open): `10/10` full, drops `0/10`, collisions `0/10`, clean `410/409.8`, wrist peak `62.9%`

| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| l2_mild | R019 legacy | 0/10 | 10% | 90% | 0 / 0.0 | 38.5 | 0/10 | 88.6% |
| l2_mild | R023 hardened | 0/10 | 80% | 20% | 0 / 0.0 | 59.5 | 0/10 | 97.3% |
| l2_mild | R024 `dwell24_open` (zero-res) | 1/10 | 80% | 10% | 410 / 41.0 | 102.5 | 2/10 | 96.3% |
| l2_mild | **R024 Zero-Init Residual PPO** | **0/10** | **90%** | **10%** | **24 / 2.4** | **80** | 3/10 | 96.0% |
| l3_vision_mild | R020 legacy | 0/10 | 90% | 10% | 0 / 0.0 | 64.5 | 9/10 | 93.3% |
| l3_vision_mild | R023 hardened | 0/10 | 90% | 10% | 0 / 0.0 | 74 | 1/10 | 92.8% |
| l3_vision_mild | R024 `dwell24_open` (zero-res) | 0/10 | 90% | 20% | 149 / 14.9 | 90 | 1/10 | 92.5% |
| l3_vision_mild | **R024 Zero-Init Residual PPO** | **0/10** | **90%** | **10%** | **18 / 1.8** | **86** | 3/10 | 95.9% |
| l3_vision_moderate | R020 legacy | 0/10 | 100% | 0% | 0 / 0.0 | 59.5 | 10/10 | 99.6% |
| l3_vision_moderate | R023 hardened | 0/10 | 70% | 30% | 0 / 0.0 | 66 | 3/10 | 91.7% |
| l3_vision_moderate | R024 `dwell24_open` (zero-res) | 0/10 | 60% | 40% | 43 / 4.3 | 86 | 2/10 | 95.2% |
| l3_vision_moderate | **R024 Zero-Init Residual PPO** | **0/10** | **70%** | **30%** | **0 / 0.0** | **79.5** | 2/10 | 98.8% |
| l2_moderate | R019 legacy | 0/10 | 70% | 30% | 0 / 0.0 | 47 | 7/10 | 92.2% |
| l2_moderate | R023 hardened | 0/10 | 100% | 0% | 0 / 0.0 | 50 | 1/10 | 95.1% |
| l2_moderate | R024 `dwell24_open` (zero-res) | 0/10 | 40% | 60% | 0 / 0.0 | 48.5 | 3/10 | 93.9% |
| l2_moderate | **R024 Zero-Init Residual PPO** | **0/10** | **70%** | **30%** | **0 / 0.0** | **53.5** | 2/10 | 96.0% |
