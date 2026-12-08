## R012 randomized Phase 2 evaluation

Seeds 100–109. 500 control steps per episode, deterministic inference with paired normalization.
The R012 promotion gate is a drop rate of at most 10% on the best checkpoint.
Historical R011 values come from the original, unrandomized velocity and ±9 mm planar reset.

| Policy / reset | Extra training steps | Drop rate | Alternating catch rate | Qualified stable catches | Longest streak | Mean landing error (m) | Mean apex delta-z (m) | R012 drop gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R011 best, original reset (archived) | 0 | 40% | 88.0% | 64 | 10 | 0.0216 | 0.489 | FAIL |
| R011 best, randomized reset | 0 | 60% | 86.9% | 53 | 10 | 0.0234 | 0.484 | FAIL |
| R012 best | 900,000 | 30% | 92.0% | 81 | 10 | 0.0249 | 0.599 | FAIL |
| R012 final | 1,000,000 | 50% | 84.2% | 48 | 9 | 0.0234 | 0.606 | FAIL |

### Paired seed outcomes

| Seed | Baseline dropped | R012 best dropped | R012 final dropped | Baseline steps | Best steps | Final steps |
|---|---|---|---|---:|---:|---:|
| 100 | no | yes | yes | 500 | 461 | 81 |
| 101 | yes | no | yes | 473 | 500 | 261 |
| 102 | yes | no | no | 158 | 500 | 500 |
| 103 | yes | yes | yes | 256 | 411 | 178 |
| 104 | yes | no | no | 404 | 500 | 500 |
| 105 | yes | no | no | 136 | 500 | 500 |
| 106 | no | no | no | 500 | 500 | 500 |
| 107 | yes | no | no | 306 | 500 | 500 |
| 108 | no | yes | yes | 500 | 138 | 125 |
| 109 | no | no | yes | 500 | 500 | 202 |

Periodic training evaluations meeting the drop gate (additional steps): [].
