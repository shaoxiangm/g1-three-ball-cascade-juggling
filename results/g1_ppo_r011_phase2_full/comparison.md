## R011 Phase 2 formal verification

Seeds 100–109, maximum 500 control steps per episode, deterministic one-episode inference.
The incoming Phase 1 policy is replayed with the same Phase 2 scene and frozen Phase 1 normalization.

| Checkpoint | Alternating stable catches / throws | Alternating catch rate | Drop rate | Longest qualified streak | Mean landing error (m) | Mean apex delta-z (m) | Qualified alternating stable catches | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| inherited (0 Phase 2 steps) | 0/1 | 0.0% | 100% | 0 | 0.1916 | 0.059 | 0 | FAIL |
| best (1,000,000 Phase 2 steps) | 66/75 | 88.0% | 40% | 10 | 0.0216 | 0.489 | 64 | FAIL |
| final (1,000,000 Phase 2 steps) | 81/91 | 89.0% | 40% | 10 | 0.0188 | 0.503 | 81 | FAIL |

### Best checkpoint criteria

| Criterion | Threshold | Best value | Result |
|---|---|---:|---|
| Alternating catch rate | ≥85% | 88.0% | PASS |
| Drop rate | ≤10% | 40% | FAIL |
| Longest qualified alternating streak | ≥5 | 10 | PASS |
| Mean landing error | ≤0.050 m | 0.0216 | PASS |
| Mean apex delta-z | ≥0.280 m | 0.489 | PASS |

### Paired seed results

| Seed | Best alternating / throws | Final alternating / throws | Best drop | Final drop | Best streak | Final streak |
|---|---:|---:|---|---|---:|---:|
| 100 | 5/6 | 10/11 | yes | no | 5 | 10 |
| 101 | 4/4 | 5/6 | no | yes | 4 | 5 |
| 102 | 3/4 | 7/8 | yes | yes | 3 | 7 |
| 103 | 10/11 | 7/8 | no | yes | 10 | 7 |
| 104 | 9/10 | 10/11 | no | no | 9 | 10 |
| 105 | 7/8 | 3/4 | yes | yes | 6 | 3 |
| 106 | 10/11 | 10/11 | no | no | 10 | 10 |
| 107 | 8/9 | 10/11 | no | no | 8 | 10 |
| 108 | 7/8 | 10/11 | no | no | 6 | 10 |
| 109 | 3/4 | 9/10 | yes | no | 3 | 9 |

Callback evaluations passing at Phase 2 sampled step: none.
