## Execution time (ms): mean over sources of the median of runs

| graph | class | n | m | Dijkstra-CPU | GPU-BF | Δ-step (Δ=1) | Δ*-step (Δ=1) | p-step (p=65536) | Gunrock | Hetero-SSSP (probe+solve) | of which probe | vs Gunrock | vs best other GPU | verified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roadNet-CA | ROAD | 1971281 | 5533214 | 273.47 | 47.85 | 41.91 | 48.30 | 44.76 | 34.39 | 10.72 | 0.084 | 3.21x | 3.21x | yes |
| roadNet-TX | ROAD | 1393383 | 3843320 | 163.29 | 39.75 | 38.52 | 44.08 | 42.64 | 31.95 | 9.44 | 0.084 | 3.38x | 3.38x | yes |
| USA-road-d.W | ROAD | 6262104 | 15119284 | 854.72 | 370.81 | 218.03 | 243.33 | 252.93 | 212.82 | 46.85 | 0.120 | 4.54x | 4.54x | yes |
| USA-road-d.CTR | ROAD | 14081816 | 33866826 | 2,306 | 1,740 | 300.32 | 356.11 | 452.58 | 828.82 | 70.22 | 0.156 | 11.80x | 4.28x | yes |
| USA-road-d.USA | ROAD | 23947347 | 57708624 | 3,929 | 3,896 | 370.58 | 448.91 | 531.01 | 1,426 | 86.29 | 0.181 | 16.53x | 4.29x | yes |
| p2p-Gnutella31 | SOCIAL | 62586 | 295784 | 11.52 | 0.40 | 0.57 | 0.81 | 0.62 | 0.68 | 0.37 | 0.070 | 1.83x | 1.09x | yes |
| web-Google | SOCIAL | 916428 | 8644102 | 289.08 | 10.36 | 5.42 | 7.25 | 5.62 | 5.50 | 4.12 | 0.140 | 1.33x | 1.31x | yes |
| wiki-Talk | SOCIAL | 2394385 | 9319130 | 619.54 | 12.91 | 8.87 | 11.39 | 11.81 | 7.24 | 4.69 | 0.130 | 1.54x | 1.54x | yes |
| soc-LiveJournal1 | SOCIAL | 4847571 | 85702474 | 2,961 | 33.07 | 23.45 | 31.23 | 29.44 | 33.03 | 20.20 | 0.199 | 1.64x | 1.16x | yes |
| com-orkut | SOCIAL | 3072627 | 234370166 | 3,088 | 47.68 | 31.76 | 45.91 | 32.16 | 90.69 | 26.35 | 0.203 | 3.44x | 1.21x | yes |
| rmat22_ef16 | SOCIAL | 4194304 | 128307310 | 1,839 | 32.61 | 29.94 | 30.49 | 32.54 | 52.87 | 20.96 | 0.167 | 2.52x | 1.43x | yes |
| rmat23_ef16 | SOCIAL | 8388608 | 258667940 | 4,421 | 67.61 | 62.87 | 65.32 | 81.19 | 126.58 | 46.21 | 0.194 | 2.74x | 1.36x | yes |

## Hetero-SSSP speedup over each method (Hetero time includes the probe; fixed-parameter baselines with the same setting for every graph)

| graph | vs Dijkstra-CPU | vs GPU-BF | vs Δ-step Δ=1 | vs Δ-step Δ=2 | vs Δ*-step Δ=1 | vs Δ*-step Δ=2 | vs p-step p=65536 | vs p-step p=1048576 | vs Gunrock |
|---|---|---|---|---|---|---|---|---|---|
| roadNet-CA | 25.50x | 4.46x | 3.91x | 3.00x | 4.50x | 3.86x | 4.17x | 5.43x | 3.21x |
| roadNet-TX | 17.29x | 4.21x | 4.08x | 3.10x | 4.67x | 3.90x | 4.52x | 5.35x | 3.38x |
| USA-road-d.W | 18.24x | 7.91x | 4.65x | 3.50x | 5.19x | 4.34x | 5.40x | 8.93x | 4.54x |
| USA-road-d.CTR | 32.84x | 24.78x | 4.28x | 3.30x | 5.07x | 4.26x | 6.44x | 25.66x | 11.80x |
| USA-road-d.USA | 45.54x | 45.15x | 4.29x | 3.30x | 5.20x | 4.34x | 6.15x | 45.80x | 16.53x |
| p2p-Gnutella31 | 31.06x | 1.09x | 1.52x | 1.37x | 2.17x | 2.02x | 1.67x | 1.66x | 1.83x |
| web-Google | 70.10x | 2.51x | 1.31x | 1.52x | 1.76x | 2.36x | 1.36x | 2.52x | 1.33x |
| wiki-Talk | 132.07x | 2.75x | 1.89x | 2.60x | 2.43x | 2.65x | 2.52x | 2.32x | 1.54x |
| soc-LiveJournal1 | 146.58x | 1.64x | 1.16x | 1.36x | 1.55x | 1.74x | 1.46x | 1.36x | 1.64x |
| com-orkut | 117.19x | 1.81x | 1.21x | 1.80x | 1.74x | 1.88x | 1.22x | 1.46x | 3.44x |
| rmat22_ef16 | 87.75x | 1.56x | 1.43x | 1.57x | 1.45x | 1.54x | 1.55x | 1.41x | 2.52x |
| rmat23_ef16 | 95.67x | 1.46x | 1.36x | 1.47x | 1.41x | 1.46x | 1.76x | 1.36x | 2.74x |
| **geo-mean** | **53.07x** | **3.78x** | **2.22x** | **2.17x** | **2.70x** | **2.64x** | **2.63x** | **3.87x** | **3.25x** |
| **faster on** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** |

## Fixed-parameter baselines: best setting per graph and sensitivity (worst/best)

Settings: Δ ∈ {1, 2} and p ∈ {2^16, 2^20}, the same for every graph. Every baseline uses Gunrock-style block-mapped load balancing.

| graph | Hetero-SSSP | Δ-step best (Δ) | Δ-step worst/best | Δ*-step best (Δ) | Δ*-step worst/best | p-step best (p) | p-step worst/best |
|---|---|---|---|---|---|---|---|
| roadNet-CA | 10.72 | 32.19 (D=2) | 1.3x | 41.36 (D=2) | 1.2x | 44.76 (p=65536) | 1.3x |
| roadNet-TX | 9.44 | 29.31 (D=2) | 1.3x | 36.86 (D=2) | 1.2x | 42.64 (p=65536) | 1.2x |
| USA-road-d.W | 46.85 | 164.07 (D=2) | 1.3x | 203.12 (D=2) | 1.2x | 252.93 (p=65536) | 1.7x |
| USA-road-d.CTR | 70.22 | 231.39 (D=2) | 1.3x | 299.31 (D=2) | 1.2x | 452.58 (p=65536) | 4.0x |
| USA-road-d.USA | 86.29 | 284.82 (D=2) | 1.3x | 374.89 (D=2) | 1.2x | 531.01 (p=65536) | 7.4x |
| p2p-Gnutella31 | 0.37 | 0.51 (D=2) | 1.1x | 0.75 (D=2) | 1.1x | 0.62 (p=1048576) | 1.0x |
| web-Google | 4.12 | 5.42 (D=1) | 1.2x | 7.25 (D=1) | 1.3x | 5.62 (p=65536) | 1.8x |
| wiki-Talk | 4.69 | 8.87 (D=1) | 1.4x | 11.39 (D=1) | 1.1x | 10.90 (p=1048576) | 1.1x |
| soc-LiveJournal1 | 20.20 | 23.45 (D=1) | 1.2x | 31.23 (D=1) | 1.1x | 27.47 (p=1048576) | 1.1x |
| com-orkut | 26.35 | 31.76 (D=1) | 1.5x | 45.91 (D=1) | 1.1x | 32.16 (p=65536) | 1.2x |
| rmat22_ef16 | 20.96 | 29.94 (D=1) | 1.1x | 30.49 (D=1) | 1.1x | 29.55 (p=1048576) | 1.1x |
| rmat23_ef16 | 46.21 | 62.87 (D=1) | 1.1x | 65.32 (D=1) | 1.0x | 62.63 (p=1048576) | 1.3x |

## Fixed-parameter baselines with one setting for all graphs (the setting that suits the baseline best)

| baseline | setting | Hetero-SSSP speedup (geo-mean) | min | max | graphs where Hetero is faster |
|---|---|---|---|---|---|
| Δ-stepping | D=2 | 2.17x | 1.36x | 3.50x | 12/12 |
| Δ*-stepping | D=2 | 2.64x | 1.46x | 4.34x | 12/12 |
| p-stepping | p=65536 | 2.63x | 1.22x | 6.44x | 12/12 |

## Gunrock cross-check: unmodified `sssp` example vs our driver (same graph, weights, source)

| graph | src | stock Gunrock sssp (ms) | driver sssp_hsg (ms) | stock --validate errors |
|---|---|---|---|---|
| roadNet-CA | 590413 | 37.1405 | 36.860 | 0 |
| roadNet-CA | 1462698 | 38.0078 | 37.633 | 0 |
| web-Google | 143327 | 4.6775 | 4.767 | 0 |
| web-Google | 872018 | 4.7025 | 5.034 | 0 |
| wiki-Talk | 1062098 | 8.00342 | 7.619 | 0 |
| wiki-Talk | 1781424 | 7.18336 | 7.396 | 0 |

## Correctness

All results certified exact.

## Ablations (ms)

| graph | Hetero-SSSP | Hetero-noPersist | Hetero-noWide | Hetero-noDefer | Hetero-noTier | Hetero-noLeaf | Hetero-forceLeaf | Hetero-forceDefer | Hetero-fixedDelta | Hetero-DeltaMode | Hetero-PMode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| roadNet-CA | 10.72 | 22.97 | 10.45 | 10.53 | 12.05 | 10.41 | 11.76 | 10.63 | 13.69 | — | 18.41 |
| roadNet-TX | 9.44 | 20.27 | 8.89 | 8.95 | 10.14 | 8.95 | 10.40 | 9.13 | 12.32 | — | 15.19 |
| USA-road-d.W | 46.85 | 100.16 | 45.51 | 45.84 | 50.51 | 45.85 | 49.14 | 48.69 | 65.21 | — | 180.15 |
| USA-road-d.CTR | 70.22 | 143.51 | 68.01 | 68.39 | 75.83 | 68.39 | 72.24 | 76.44 | 94.06 | — | 1,032 |
| USA-road-d.USA | 86.29 | 178.66 | 85.07 | 85.64 | 98.45 | 85.65 | 89.44 | 95.00 | 116.14 | — | 2,077 |
| p2p-Gnutella31 | 0.37 | 0.82 | 0.37 | 0.45 | 0.53 | 0.36 | 0.37 | 0.37 | 0.44 | — | 0.39 |
| web-Google | 4.12 | 4.64 | 4.08 | 4.34 | 20.91 | 4.06 | 4.13 | 4.06 | 4.45 | — | 6.95 |
| wiki-Talk | 4.69 | 4.95 | 5.05 | 6.26 | 97.82 | 6.43 | 4.76 | 4.62 | 4.59 | — | 6.49 |
| soc-LiveJournal1 | 20.20 | 20.64 | 21.99 | 22.00 | 49.47 | 21.31 | 20.13 | 20.12 | 20.61 | — | 32.08 |
| com-orkut | 26.35 | 26.37 | 31.40 | 27.68 | 60.29 | 26.21 | 27.13 | 26.22 | 27.16 | — | 49.95 |
| rmat22_ef16 | 20.96 | 20.73 | 24.87 | 24.43 | 170.33 | 21.24 | 20.79 | 20.90 | 20.66 | — | 27.61 |
| rmat23_ef16 | 46.21 | 45.31 | 51.40 | 52.02 | 255.94 | 47.04 | 46.06 | 46.22 | 44.78 | — | 55.86 |

