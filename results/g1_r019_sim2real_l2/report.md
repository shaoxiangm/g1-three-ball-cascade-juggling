# R019 Phase 3 zero-residual stress tests

Ten seeds (100–109), 500 steps each. Episodes with an air collision contribute zero to clean cascade statistics.

| Run | Completed | Drop rate | Air collision rate | Longest clean | Mean clean | Median duration (steps) | Failure observations |
|---|---:|---:|---:|---:|---:|---:|---|
| l1_showcase | 10/10 | 0% | 0% | 412 | 412.0 | 500 | - |
| l2_mild | 0/10 | 10% | 90% | 0 | 0.0 | 38.5 | air_collision x9, flight_not_secured x1 |
| l2_moderate | 0/10 | 70% | 30% | 0 | 0.0 | 47 | air_collision x3, flight_not_secured x4, lost_from_hand x3 |
| l2_stress | 0/10 | 100% | 0% | 0 | 0.0 | 32 | flight_not_secured x4, lost_from_hand x6 |
| torque_only | 1/10 | 60% | 30% | 406 | 40.6 | 97 | air_collision x3, flight_not_secured x4, lost_from_hand x2 |
| delay_only | 0/10 | 60% | 40% | 0 | 0.0 | 47.5 | air_collision x4, flight_not_secured x5, lost_from_hand x1 |
| encoder_only | 1/10 | 30% | 60% | 411 | 46.2 | 57 | air_collision x6, flight_not_secured x3 |
| physics_only | 0/10 | 20% | 80% | 0 | 0.0 | 37 | air_collision x8, flight_not_secured x2 |

## l1_showcase

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 500 | 412 | [9, 9, 10] | completed | [] |
| 101 | 500 | 412 | [9, 9, 10] | completed | [] |
| 102 | 500 | 412 | [9, 9, 10] | completed | [] |
| 103 | 500 | 412 | [9, 9, 10] | completed | [] |
| 104 | 500 | 412 | [9, 9, 10] | completed | [] |
| 105 | 500 | 412 | [9, 9, 10] | completed | [] |
| 106 | 500 | 412 | [9, 9, 10] | completed | [] |
| 107 | 500 | 412 | [9, 9, 10] | completed | [] |
| 108 | 500 | 412 | [9, 9, 10] | completed | [] |
| 109 | 500 | 412 | [9, 9, 10] | completed | [] |

## l2_mild

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 101 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 102 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 103 | 57 | 0 | [1, 0, 1] | air_collision | [] |
| 104 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 105 | 58 | 0 | [0, 0, 1] | flight_not_secured | [0] |
| 106 | 39 | 0 | [0, 0, 0] | air_collision | [] |
| 107 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 108 | 57 | 0 | [0, 0, 1] | air_collision | [] |
| 109 | 58 | 0 | [0, 0, 1] | air_collision | [] |

## l2_moderate

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 48 | 0 | [0, 0, 1] | air_collision | [] |
| 101 | 50 | 0 | [0, 0, 1] | lost_from_hand | [1] |
| 102 | 32 | 0 | [0, 0, 0] | flight_not_secured | [0] |
| 103 | 54 | 0 | [0, 0, 1] | flight_not_secured | [1] |
| 104 | 31 | 0 | [0, 0, 0] | flight_not_secured | [0] |
| 105 | 39 | 0 | [0, 0, 0] | air_collision | [] |
| 106 | 25 | 0 | [0, 0, 0] | air_collision | [] |
| 107 | 46 | 0 | [0, 0, 1] | lost_from_hand | [1] |
| 108 | 51 | 0 | [0, 0, 1] | lost_from_hand | [1] |
| 109 | 60 | 0 | [0, 0, 1] | flight_not_secured | [0] |

## l2_stress

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 45 | 0 | [0, 0, 1] | lost_from_hand | [1] |
| 101 | 33 | 0 | [0, 0, 0] | flight_not_secured | [0] |
| 102 | 28 | 0 | [0, 0, 0] | lost_from_hand | [0] |
| 103 | 45 | 0 | [0, 0, 1] | flight_not_secured | [1] |
| 104 | 30 | 0 | [0, 0, 0] | lost_from_hand | [0] |
| 105 | 31 | 0 | [0, 0, 0] | lost_from_hand | [0] |
| 106 | 35 | 0 | [0, 0, 0] | lost_from_hand | [0] |
| 107 | 30 | 0 | [0, 0, 0] | flight_not_secured | [0] |
| 108 | 30 | 0 | [0, 0, 0] | lost_from_hand | [0] |
| 109 | 61 | 0 | [0, 0, 1] | flight_not_secured | [0] |

## torque_only

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 97 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 101 | 97 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 102 | 105 | 0 | [2, 1, 2] | lost_from_hand | [2] |
| 103 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 104 | 500 | 406 | [9, 9, 10] | completed | [] |
| 105 | 101 | 0 | [2, 1, 1] | lost_from_hand | [2] |
| 106 | 97 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 107 | 57 | 0 | [1, 0, 1] | air_collision | [] |
| 108 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 109 | 91 | 0 | [1, 1, 1] | flight_not_secured | [2] |

## delay_only

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 47 | 0 | [0, 0, 1] | flight_not_secured | [1] |
| 101 | 28 | 0 | [0, 0, 0] | air_collision | [] |
| 102 | 78 | 0 | [1, 0, 1] | flight_not_secured | [1] |
| 103 | 48 | 0 | [0, 0, 1] | lost_from_hand | [1] |
| 104 | 47 | 0 | [0, 0, 1] | air_collision | [] |
| 105 | 51 | 0 | [0, 0, 1] | flight_not_secured | [0] |
| 106 | 41 | 0 | [0, 0, 0] | flight_not_secured | [0] |
| 107 | 49 | 0 | [0, 0, 1] | air_collision | [] |
| 108 | 24 | 0 | [0, 0, 0] | air_collision | [] |
| 109 | 61 | 0 | [0, 0, 1] | flight_not_secured | [1] |

## encoder_only

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 57 | 0 | [1, 0, 1] | air_collision | [] |
| 101 | 98 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 102 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 103 | 57 | 0 | [1, 0, 1] | air_collision | [] |
| 104 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 105 | 38 | 0 | [0, 0, 0] | air_collision | [] |
| 106 | 180 | 51 | [3, 3, 2] | flight_not_secured | [2] |
| 107 | 98 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 108 | 500 | 411 | [9, 9, 10] | completed | [] |
| 109 | 57 | 0 | [1, 0, 1] | air_collision | [] |

## physics_only

| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |
|---|---:|---:|---|---|---|
| 100 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 101 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 102 | 98 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 103 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 104 | 57 | 0 | [1, 0, 1] | air_collision | [] |
| 105 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 106 | 92 | 0 | [1, 1, 1] | flight_not_secured | [2] |
| 107 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 108 | 37 | 0 | [0, 0, 0] | air_collision | [] |
| 109 | 38 | 0 | [0, 0, 0] | air_collision | [] |
