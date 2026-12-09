# v2.0-sim2real Unified Config Formal 10-Seed (100-109) Acceptance

- Unified config: `results/g1_r030_v2_release/selected_v2_unified.json` (`v2.0-sim2real-unified`)
- Sensor-mode branching: strictly checks `self.vision_settings is not None`

| Level | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak | Min margin (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | 10/10 | 0% | 0% | 411 / 411.0 | 500.0 | 0/10 | 41.5% | +0.1727 |
| `l2_mild` | 2/10 | 40% | 40% | 411 / 82.1 | 75.0 | 2/10 | 97.3% | -0.1246 |
| `l3_vision_mild` | 3/10 | 20% | 50% | 410 / 123.0 | 77.5 | 0/10 | 61.0% | +0.1676 |
| `l3_vision_moderate` | 2/10 | 50% | 30% | 411 / 93.5 | 79.5 | 1/10 | 98.9% | -0.1064 |
| `l2_moderate` | 0/10 | 90% | 10% | 0 / 0.0 | 55.0 | 3/10 | 94.3% | -0.1826 |

## Per-Episode Seeds (100-109)

| Level | Seed | Steps | Clean cascade | Catches | Outcome | Wrist peak | Min margin (rad) |
|---|---:|---:|---:|---:|---|---:|---:|
| `l1_showcase` | 100 | 500 | 411 | 27 | completed | 41.4% | +0.1728 |
| `l1_showcase` | 101 | 500 | 411 | 27 | completed | 41.5% | +0.1727 |
| `l1_showcase` | 102 | 500 | 411 | 27 | completed | 41.2% | +0.1728 |
| `l1_showcase` | 103 | 500 | 411 | 27 | completed | 41.3% | +0.1728 |
| `l1_showcase` | 104 | 500 | 411 | 27 | completed | 41.4% | +0.1728 |
| `l1_showcase` | 105 | 500 | 411 | 27 | completed | 40.9% | +0.1730 |
| `l1_showcase` | 106 | 500 | 411 | 27 | completed | 41.5% | +0.1727 |
| `l1_showcase` | 107 | 500 | 411 | 27 | completed | 41.4% | +0.1728 |
| `l1_showcase` | 108 | 500 | 411 | 27 | completed | 41.4% | +0.1728 |
| `l1_showcase` | 109 | 500 | 411 | 27 | completed | 40.9% | +0.1730 |
| `l2_mild` | 100 | 72 | 0 | 1 | dropped | 62.2% | +0.1509 |
| `l2_mild` | 101 | 59 | 0 | 1 | air_collision | 67.6% | +0.1642 |
| `l2_mild` | 102 | 99 | 0 | 1 | dropped | 97.3% | -0.1246 |
| `l2_mild` | 103 | 500 | 411 | 27 | completed | 62.9% | +0.1664 |
| `l2_mild` | 104 | 40 | 0 | 0 | air_collision | 38.3% | +0.1766 |
| `l2_mild` | 105 | 38 | 0 | 0 | air_collision | 61.0% | +0.1689 |
| `l2_mild` | 106 | 500 | 410 | 27 | completed | 64.1% | +0.1683 |
| `l2_mild` | 107 | 71 | 0 | 1 | dropped | 71.5% | -0.1152 |
| `l2_mild` | 108 | 78 | 0 | 2 | air_collision | 81.8% | +0.1657 |
| `l2_mild` | 109 | 96 | 0 | 2 | dropped | 71.3% | +0.1777 |
| `l3_vision_mild` | 100 | 73 | 0 | 1 | dropped | 61.0% | +0.1676 |
| `l3_vision_mild` | 101 | 77 | 0 | 2 | air_collision | 35.9% | +0.1700 |
| `l3_vision_mild` | 102 | 500 | 410 | 27 | completed | 50.6% | +0.1685 |
| `l3_vision_mild` | 103 | 59 | 0 | 1 | air_collision | 40.6% | +0.1703 |
| `l3_vision_mild` | 104 | 78 | 0 | 2 | air_collision | 40.0% | +0.1709 |
| `l3_vision_mild` | 105 | 58 | 0 | 1 | air_collision | 38.9% | +0.1708 |
| `l3_vision_mild` | 106 | 500 | 410 | 27 | completed | 45.8% | +0.1677 |
| `l3_vision_mild` | 107 | 77 | 0 | 2 | air_collision | 33.7% | +0.1734 |
| `l3_vision_mild` | 108 | 99 | 0 | 2 | dropped | 38.3% | +0.1718 |
| `l3_vision_mild` | 109 | 500 | 410 | 27 | completed | 48.2% | +0.1679 |
| `l3_vision_moderate` | 100 | 500 | 405 | 27 | completed | 68.4% | +0.1428 |
| `l3_vision_moderate` | 101 | 71 | 0 | 1 | dropped | 68.0% | +0.0161 |
| `l3_vision_moderate` | 102 | 60 | 0 | 1 | air_collision | 60.3% | +0.1702 |
| `l3_vision_moderate` | 103 | 500 | 411 | 26 | completed | 64.2% | +0.1546 |
| `l3_vision_moderate` | 104 | 75 | 0 | 1 | dropped | 42.6% | +0.1718 |
| `l3_vision_moderate` | 105 | 38 | 0 | 0 | air_collision | 61.0% | +0.1624 |
| `l3_vision_moderate` | 106 | 39 | 0 | 0 | air_collision | 69.1% | +0.1731 |
| `l3_vision_moderate` | 107 | 178 | 87 | 7 | dropped | 98.9% | -0.1064 |
| `l3_vision_moderate` | 108 | 84 | 0 | 1 | dropped | 65.9% | +0.1613 |
| `l3_vision_moderate` | 109 | 124 | 32 | 4 | dropped | 65.6% | +0.1728 |
| `l2_moderate` | 100 | 48 | 0 | 0 | dropped | 80.4% | -0.1487 |
| `l2_moderate` | 101 | 41 | 0 | 0 | air_collision | 71.4% | +0.1624 |
| `l2_moderate` | 102 | 35 | 0 | 0 | dropped | 73.9% | +0.1824 |
| `l2_moderate` | 103 | 70 | 0 | 0 | dropped | 84.6% | +0.1034 |
| `l2_moderate` | 104 | 51 | 0 | 0 | dropped | 80.3% | +0.1682 |
| `l2_moderate` | 105 | 81 | 0 | 1 | dropped | 82.4% | +0.1629 |
| `l2_moderate` | 106 | 64 | 0 | 0 | dropped | 81.2% | +0.1692 |
| `l2_moderate` | 107 | 57 | 0 | 0 | dropped | 85.4% | -0.1006 |
| `l2_moderate` | 108 | 53 | 0 | 1 | dropped | 79.8% | +0.1133 |
| `l2_moderate` | 109 | 76 | 0 | 0 | dropped | 94.3% | -0.1826 |
