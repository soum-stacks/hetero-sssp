## Correctness

All results certified exact.

## Out-of-core (R-MAT, ms; OOM = did not fit)

| graph | n | m (directed) | method | device | hybrid (ours) | zerocopy | uvm |
|---|---|---|---|---|---|---|---|
| rmat25_ef16 | 33554432 | 1047219254 | Hetero-SSSP | 215.62 | 217.53 | 1,129 | 216.00 |
| rmat25_ef16 | 33554432 | 1047219254 | GPU-BF | 337.50 |  | 1,372 | 337.59 |
| rmat26_ef16 | 67108864 | 2103859294 | Hetero-SSSP | 414.46 | 414.06 | 2,216 | 414.28 |
| rmat26_ef16 | 67108864 | 2103859294 | GPU-BF | 702.27 |  | 2,827 | 701.87 |
| rmat27_ef16 | 134217728 | 4223298634 | Hetero-SSSP | OOM | 2,274 | 4,429 | 1,158,081 |
| rmat27_ef16 | 134217728 | 4223298634 | GPU-BF | OOM |  | 4,299 | 596,185 |

