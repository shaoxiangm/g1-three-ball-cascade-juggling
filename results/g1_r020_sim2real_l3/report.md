# R020 Phase 3 delayed vision

Position and velocity RMSE use the Euclidean vector error in flight. Landing amplification is landing XY RMSE divided by current XY position RMSE on the same valid forecast samples.

| Run | Full | Drops | Collisions | Mean step | Position RMSE (mm) | Velocity RMSE (m/s) | Landing RMSE (mm) | Amplification | Valid landing forecasts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mild_raw | 0/10 | 80% | 20% | 64.2 | 36.170 | 0.539 | 65.215 | 4.217 | 382/382 |
| mild_kf | 0/10 | 90% | 10% | 63.9 | 5.221 | 0.192 | 8.451 | 4.158 | 371/372 |
| moderate_kf | 0/10 | 100% | 0% | 61.9 | 15.926 | 0.399 | 13.151 | 3.098 | 376/378 |

## Paired Mild playback on identical L1 trajectories

| Observer | Position RMSE (mm) | Velocity RMSE (m/s) | Landing RMSE (mm) | Amplification | Valid |
|---|---:|---:|---:|---:|---:|
| raw | 37.539 | 0.521 | 64.024 | 6.777 | 4460/4460 |
| kf | 3.774 | 0.111 | 8.845 | 4.368 | 4454/4460 |

## mild_raw

| Seed | Steps | Outcome | Received | Dropped camera samples |
|---:|---:|---|---:|---:|
| 100 | 38 | collision | 218 | 4 |
| 101 | 74 | drop | 423 | 12 |
| 102 | 84 | drop | 494 | 7 |
| 103 | 59 | drop | 340 | 9 |
| 104 | 59 | drop | 337 | 8 |
| 105 | 62 | collision | 363 | 3 |
| 106 | 58 | drop | 339 | 6 |
| 107 | 74 | drop | 428 | 10 |
| 108 | 75 | drop | 441 | 6 |
| 109 | 59 | drop | 343 | 3 |

## mild_kf

| Seed | Steps | Outcome | Received | Dropped camera samples |
|---:|---:|---|---:|---:|
| 100 | 38 | collision | 218 | 4 |
| 101 | 70 | drop | 402 | 12 |
| 102 | 74 | drop | 430 | 5 |
| 103 | 74 | drop | 429 | 9 |
| 104 | 59 | drop | 337 | 8 |
| 105 | 59 | drop | 342 | 3 |
| 106 | 58 | drop | 339 | 6 |
| 107 | 74 | drop | 428 | 10 |
| 108 | 74 | drop | 429 | 6 |
| 109 | 59 | drop | 343 | 3 |

## moderate_kf

| Seed | Steps | Outcome | Received | Dropped camera samples |
|---:|---:|---|---:|---:|
| 100 | 59 | drop | 199 | 11 |
| 101 | 59 | drop | 196 | 11 |
| 102 | 60 | drop | 201 | 9 |
| 103 | 59 | drop | 200 | 7 |
| 104 | 60 | drop | 207 | 3 |
| 105 | 59 | drop | 200 | 7 |
| 106 | 60 | drop | 200 | 10 |
| 107 | 70 | drop | 236 | 13 |
| 108 | 59 | drop | 196 | 11 |
| 109 | 74 | drop | 251 | 10 |
