## Out-of-core systems on the same graphs, weights (round(w·1000)) and source (ms; verified by certificate)

| graph | Hetero-SSSP (all in GPU) | **Hetero-SSSP hybrid (ours)** | EMOGI (VLDB'21) | Subway (EuroSys'20) | HyTGraph (ICDE'23) | ours vs best other |
|---|---|---|---|---|---|---|
| rmat25_ef16 | 214.74 | 227.56 | 924.89 | 1,154 | 612.78 | 2.69x |
| rmat26_ef16 | 415.26 | 440.64 | 1,891 | 2,413 | 1,402 | 3.18x |
| rmat27_ef16 | does not fit (24 GB) | 1,150 | 3,344 | 9,179 | 2,185 | 1.90x |

### Out-of-core design ablation, rmat27_ef16 (ms; GPU edge share; vs ours)

| variant | mem | ms | GPU edges | relative to ours |
|---|---|---|---|---|
| **ours**: degree-aware placement; host lists < 512 edges read whole | hybrid | 1,150 | 50% | 1.00x |
| degree-aware, every host list split light/heavy | hybrid | 1,150 | 50% | 1.00x |
| degree-aware, every host list read whole | hybrid | 1,280 | 50% | 1.11x |
| vertex-id prefix placement (runs 1-6) | hybrid-prefix | 1,694 | 50% | 1.47x |
| id-prefix, every host list read whole | hybrid-prefix | 1,855 | 50% | 1.61x |
| id-prefix, every host list split (ooct1 design + aligned reads) | hybrid-prefix | 2,379 | 50% | 2.07x |
| zero-copy, every list read whole | zerocopy | 3,005 | 0% | 2.61x |
| all lists in host memory (zero-copy, as EMOGI) | zerocopy | 3,040 | 0% | 2.64x |
| zero-copy, every list split light/heavy | zerocopy | 4,411 | 0% | 3.84x |

## Correctness

All results certified exact.

## EMOGI variants (diagnostic; ms, certificate)

| graph | binary / kernel | memory | ms | reached | certificate |
|---|---|---|---|---|---|
| rmat25_ef16 | EMOGI-VLDB21-sssp-type1 | zerocopy | 923.29 | 17050999 | OK |
| rmat25_ef16 | EMOGI-VLDB21-sssp-type2 | device | 275.86 | 17050999 | OK |
| rmat25_ef16 | EMOGI-VLDB21-sssp_float-type2 | zerocopy | 1,388 | 17050526 | WRONG |
| rmat25_ef16 | EMOGI-VLDB21-sssp_float-type2 | device | 303.77 | 17050519 | WRONG |

