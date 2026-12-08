## R010 Phase 1 formal verification

Seeds 100–109, 500 control steps per episode, deterministic one-episode inference.

| Checkpoint | Mean apex delta-z (m) | Mean landing error (m) | Drop rate | Longest consecutive qualified catches | Total qualified stable catches | Verdict |
|---|---:|---:|---:|---:|---:|---|
| R009 residual final (200,000), archived | 0.525 | 0.0091 | 50% | 7 | 47 | FAIL |
| R010 best (450,000) | 0.377 | 0.0072 | 0% | 10 | 67 | PASS |
| R010 final (500,000) | 0.373 | 0.0158 | 30% | 10 | 67 | FAIL |

### Best checkpoint criteria

| Criterion | Threshold | Best value | Result |
|---|---|---:|---|
| Mean apex delta-z | >=0.280 m | 0.377 m | PASS |
| Mean landing error | <=0.050 m | 0.0072 m | PASS |
| Drop rate | <=10% | 0% | PASS |
| Longest qualifying catch streak | >=5 | 10 | PASS |

### Paired episode results

| Seed | Best apex delta-z (m) | Final apex delta-z (m) | Best error (m) | Final error (m) | Best drop | Final drop | Best streak | Final streak |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 100 | 0.379 | 0.342 | 0.0066 | 0.0041 | no | no | 5 | 4 |
| 101 | 0.379 | 0.353 | 0.0071 | 0.0042 | no | no | 6 | 5 |
| 102 | 0.372 | 0.381 | 0.0026 | 0.0110 | no | no | 2 | 6 |
| 103 | 0.376 | 0.376 | 0.0073 | 0.0047 | no | no | 5 | 7 |
| 104 | 0.386 | 0.387 | 0.0111 | 0.0050 | no | no | 8 | 9 |
| 105 | 0.376 | 0.366 | 0.0069 | 0.0045 | no | yes | 10 | 6 |
| 106 | 0.368 | 0.377 | 0.0050 | 0.0190 | no | yes | 8 | 4 |
| 107 | 0.379 | 0.375 | 0.0041 | 0.0078 | no | no | 5 | 8 |
| 108 | 0.380 | 0.396 | 0.0085 | 0.1407 | no | yes | 9 | 4 |
| 109 | 0.370 | 0.375 | 0.0074 | 0.0039 | no | no | 9 | 10 |

Training callback PASS steps: 450,000, 475,000, 500,000.
