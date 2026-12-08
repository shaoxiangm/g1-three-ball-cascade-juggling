## R015 three-ball cascade formal evaluation

Seeds 100–109, deterministic per-episode inference with each policy's frozen normalization.
Each episode has up to 500 control steps. The longest clean cascade excludes episodes with any airborne ball–ball collision.

| Policy | Additional Phase 3 steps | Drop rate | Longest clean cascade (steps) | Longest cascade before collision or drop (steps) | Qualified stable cross-hand catches | Collision episodes | Full episodes | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Zero residual | 0 | 100% | 0 | 0 | 10 | 8/10 | 0/10 | FAIL |
| Inherited R014 | 0 | 100% | 0 | 0 | 3 | 2/10 | 0/10 | FAIL |
| Best | 350,000 | 100% | 0 | 0 | 11 | 10/10 | 0/10 | FAIL |
| Final | 3,000,000 | 100% | 0 | 0 | 10 | 2/10 | 0/10 | FAIL |

### Formal criteria for the best checkpoint

| Criterion | Threshold | Value | Result |
|---|---|---:|---|
| Episode drop rate | ≤20% | 100% | FAIL |
| Longest collision-free cascade | ≥400 steps | 0 | FAIL |

### Paired seeds

Each cell reports clean cascade steps / qualified stable catches / dropped (yes or no).

| Seed | Zero residual | Inherited R014 | Best | Final |
|---|---|---|---|---|
| 100 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 101 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 102 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 103 | 0 / 1 / yes | 0 / 1 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 104 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 105 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 106 | 0 / 1 / yes | 0 / 1 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 107 | 0 / 1 / yes | 0 / 1 / yes | 0 / 2 / yes | 0 / 1 / yes |
| 108 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |
| 109 | 0 / 1 / yes | 0 / 0 / yes | 0 / 1 / yes | 0 / 1 / yes |

Additional steps with a formal callback PASS: [].
