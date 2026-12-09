# Phase 4 Benchmarks Summary (Seeds 100-109)

Total wall time: 145.9 s

## Benchmark 1: Mode A (5 Realism Levels, 500 steps)
| Level | Full 500 | Drop | Coll | Longest/Mean Clean | Median Steps | Viol | Wrist | Roll/Pitch | Z-drift | Leg/Wheel Tq | RT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l1_showcase` | 9/10 | 0% | 10% | 410/366.6 | 500.0 | 0/10 | 38.8% | 0.34/0.24deg | 0.22cm | 34.2%/3.8% | 0.76x |
| `l2_mild` | 1/10 | 60% | 30% | 410/49.3 | 79.0 | 2/10 | 85.3% | 0.60/0.37deg | 0.27cm | 60.6%/5.9% | 0.70x |
| `l3_vision_mild` | 1/10 | 50% | 40% | 410/54.4 | 75.0 | 2/10 | 96.0% | 0.49/0.52deg | 0.44cm | 69.9%/16.2% | 0.67x |
| `l3_vision_moderate` | 0/10 | 40% | 60% | 0/0.0 | 73.5 | 1/10 | 100.0% | 0.59/0.70deg | 0.31cm | 59.0%/12.6% | 0.62x |
| `l2_moderate` | 0/10 | 90% | 10% | 0/0.0 | 46.0 | 4/10 | 96.6% | 1.62/0.65deg | 0.84cm | 100.0%/14.4% | 0.60x |

## Benchmark 2: Mode B Active Chase, Push Recovery & Noisy Eval
| Scenario | Full | Drop | Coll | Longest/Mean Clean | Median Steps | Max X disp | Max Pitch | Max Roll | Leg/Wheel Tq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b2a_drift_modeA` | 1/10 | 80% | 10% | 660/486.4 | 615.0 | 1.35cm | 0.46deg | 0.69deg | 64.9%/9.5% |
| `b2a_drift_modeB` | 2/10 | 70% | 10% | 660/500.7 | 626.5 | 13.10cm | 0.60deg | 0.73deg | 81.4%/14.6% |
| `b2b_push60N_modeA` | 9/10 | 0% | 10% | 410/366.6 | 500.0 | 1.65cm | 0.39deg | 0.35deg | 34.2%/4.7% |
| `b2b_push60N_modeB` | 9/10 | 0% | 10% | 410/367.8 | 500.0 | 9.80cm | 0.38deg | 0.35deg | 34.3%/5.3% |
| `b2c_modeB_l2_mild` | 1/10 | 50% | 40% | 410/51.6 | 73.5 | 13.82cm | 0.60deg | 0.63deg | 87.1%/9.9% |
| `b2c_modeB_l3_vision_mild` | 1/10 | 50% | 40% | 408/91.1 | 74.5 | 16.06cm | 0.88deg | 0.50deg | 55.7%/15.3% |