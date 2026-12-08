## R014 Phase 2 formal verification

Seeds 100–109, deterministic one-episode inference, paired normalization and 500-step episode limit.
All rows use R012 physics and the same reset distribution. The R012 baseline uses the archived ten-seed result.

| Checkpoint | Additional steps | Drop rate | Alternating catch rate | Qualified stable catches | Longest qualified streak | Mean landing error (m) | Mean apex delta-z (m) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R012 best (archived) | 0 | 30% | 92.0% | 81 | 10 | 0.0249 | 0.599 | FAIL |
| R014 best | 750,000 | 0% | 89.8% | 88 | 9 | 0.0217 | 0.651 | PASS |
| R014 final | 2,000,000 | 70% | 82.4% | 42 | 9 | 0.0526 | 0.783 | FAIL |

### Best checkpoint criteria

| Criterion | Threshold | Value | Result |
|---|---|---:|---|
| Drop rate | ≤10% | 0% | PASS |
| Alternating catch rate | ≥85% | 89.8% | PASS |
| Longest qualified streak | ≥5 | 9 | PASS |
| Mean landing error | ≤0.050 m | 0.0217 m | PASS |
| Mean relative apex | ≥0.280 m | 0.651 m | PASS |

### Paired seed results

| Seed | Best drop | Final drop | Best cross / throws | Final cross / throws | Best streak | Final streak |
|---|---|---|---:|---:|---:|---:|
| 100 | no | yes | 9/10 | 2/3 | 9 | 2 |
| 101 | no | yes | 9/10 | 3/4 | 9 | 3 |
| 102 | no | yes | 9/10 | 4/5 | 9 | 4 |
| 103 | no | no | 9/10 | 9/10 | 9 | 9 |
| 104 | no | yes | 9/10 | 1/2 | 9 | 1 |
| 105 | no | no | 9/10 | 9/9 | 9 | 9 |
| 106 | no | no | 8/9 | 8/9 | 8 | 8 |
| 107 | no | yes | 9/10 | 3/4 | 9 | 3 |
| 108 | no | yes | 8/9 | 2/3 | 8 | 2 |
| 109 | no | yes | 9/10 | 1/2 | 9 | 1 |

Additional steps with a callback PASS: [750000, 800000].
Lowest callback drop rate: 10%.
