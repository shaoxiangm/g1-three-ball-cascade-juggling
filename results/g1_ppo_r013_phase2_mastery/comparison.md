## R013 Phase 2 formal verification

Seeds 100–109. Deterministic inference with paired observation normalization and a 500-step episode limit.
Both R012 control rows use one frozen checkpoint and the same randomized physical resets. Only the applied residual bound differs.

| Policy | Additional steps | Drop rate | Alternating catch rate | Qualified stable catches | Longest streak | Landing error (m) | Mean apex delta-z (m) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R012 weights, ±5 cm | 0 | 30% | 93.2% | 82 | 10 | 0.0258 | 0.599 | FAIL |
| R012 weights, ±12 cm | 0 | 80% | 84.7% | 50 | 9 | 0.0731 | 0.621 | FAIL |
| R013 best | 50,000 | 60% | 87.3% | 55 | 9 | 0.0481 | 0.614 | FAIL |
| R013 final | 1,000,000 | 70% | 82.2% | 37 | 7 | 0.0209 | 0.811 | FAIL |

### Best checkpoint criteria

| Criterion | Threshold | Value | Result |
|---|---|---:|---|
| Drop rate | ≤10% | 60% | FAIL |
| Alternating catch rate | ≥85% | 87.3% | PASS |
| Longest qualified catch streak | ≥5 | 9 | PASS |
| Mean landing error | ≤0.05 m | 0.0481 m | PASS |
| Mean relative apex | ≥0.28 m | 0.614 m | PASS |

### Paired episodes

| Seed | 5 cm control drop | 12 cm control drop | Best drop | Final drop | Best cross / throws | Final cross / throws |
|---|---|---|---|---|---:|---:|
| 100 | no | yes | yes | yes | 1/1 | 3/4 |
| 101 | no | no | yes | yes | 7/8 | 1/2 |
| 102 | yes | yes | no | no | 9/10 | 7/8 |
| 103 | yes | yes | no | no | 9/10 | 6/6 |
| 104 | no | yes | no | yes | 9/9 | 5/6 |
| 105 | no | yes | yes | yes | 2/3 | 3/4 |
| 106 | no | no | yes | yes | 2/3 | 0/0 |
| 107 | no | yes | yes | yes | 8/9 | 3/4 |
| 108 | yes | yes | yes | yes | 1/2 | 2/3 |
| 109 | no | yes | no | no | 7/8 | 7/8 |

Additional steps with a formal callback PASS: [].
