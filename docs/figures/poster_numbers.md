# Hetero-SSSP: final results for the poster (run 7 + ooct3, 12 Dec 2026)

All numbers: NVIDIA RTX A5000 (24 GB), CDS teaching cluster, CUDA 11.8. Every result of every method, including EMOGI, Subway and HyTGraph, was checked exact by the same parallel optimality certificate. The first source of each graph was also checked against CPU Dijkstra.

## Headline numbers

**Fixed-parameter baselines use one setting for every graph** (Δ = 1 and Δ = 2; p = 2^16 and 2^20), with no per-graph tuning. Weights are U[0.1, 1), mean 0.55. Hetero-SSSP sets and adapts Δ itself.

- **vs Gunrock v2.0 (essentials):** faster on 12/12 graphs.
  - Geo-mean **3.25×**, from 1.33× (web-Google) to **16.5×** (USA-road).
- **vs Δ-stepping:** **2.22×** (Δ=1) and **2.17×** (Δ=2) geo-mean.
- **vs Δ*-stepping:** **2.70×** / **2.64×**.
- **vs p-stepping:** **2.63×** (p=2^16) / **3.87×** (p=2^20).
- Hetero-SSSP is faster on **12/12** graphs against **every** setting of every baseline. The smallest margin is 1.16× (LiveJournal vs Δ-stepping Δ=1).
- **vs the fastest of all other GPU methods on each graph** (Gunrock, BF and every Δ/p setting, best per graph): faster on **12/12**.
  - Geo-mean **1.89×**.
  - Road graphs: 3.0–3.5×.
  - Social/web/R-MAT: 1.09–1.54×.
- **Other baselines:** vs GPU Bellman-Ford **3.78×**; vs CPU Dijkstra **53×**.
- **Graphs larger than GPU memory** (rmat27: 134 M vertices, 4.2 B edges, 34 GB):
  - Hetero-SSSP **1.15 s**, vs HyTGraph (ICDE'23) 2.19 s (**1.90×**), EMOGI (VLDB'21) 3.34 s (2.91×) and Subway (EuroSys'20) 9.18 s (8.0×).
  - Gunrock cannot load it (32-bit edge ids, > 2^31 edges).
- **Out-of-core systems on graphs that fit:** 2.69× (rmat25) and 3.18× (rmat26) faster than the best of EMOGI, Subway and HyTGraph.
- **Gunrock is the real thing:** Gunrock's unmodified `sssp` example binary and our driver agree within 5% (e.g. roadNet-CA 37.1 vs 36.9 ms), with 0 validation errors.

## Per-graph times (ms; mean over 4 sources of the median of 3 runs after 1 warm-up)

| graph | Dijkstra (CPU) | GPU-BF | Δ-step Δ=1 | Δ-step Δ=2 | Δ*-step Δ=1 | Δ*-step Δ=2 | p-step 2^16 | p-step 2^20 | Gunrock | **Hetero-SSSP** | vs Gunrock | vs fastest other GPU method |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roadNet-CA | 273.5 | 47.9 | 41.9 | 32.2 | 48.3 | 41.4 | 44.8 | 58.2 | 34.4 | **10.7** | 3.21× | 3.00× |
| roadNet-TX | 163.3 | 39.7 | 38.5 | 29.3 | 44.1 | 36.9 | 42.6 | 50.5 | 32.0 | **9.44** | 3.38× | 3.10× |
| USA-W | 854.7 | 370.8 | 218.0 | 164.1 | 243.3 | 203.1 | 252.9 | 418.4 | 212.8 | **46.9** | 4.54× | 3.50× |
| USA-CTR | 2,306 | 1,740 | 300.3 | 231.4 | 356.1 | 299.3 | 452.6 | 1,802 | 828.8 | **70.2** | 11.80× | 3.30× |
| USA-road | 3,929 | 3,896 | 370.6 | 284.8 | 448.9 | 374.9 | 531.0 | 3,952 | 1,426 | **86.3** | 16.53× | 3.30× |
| p2p-Gnutella31 | 11.5 | 0.40 | 0.57 | 0.51 | 0.81 | 0.75 | 0.62 | 0.62 | 0.68 | **0.37** | 1.83× | 1.09× |
| web-Google | 289.1 | 10.4 | 5.42 | 6.27 | 7.25 | 9.75 | 5.62 | 10.4 | 5.50 | **4.12** | 1.33× | 1.31× |
| wiki-Talk | 619.5 | 12.9 | 8.87 | 12.2 | 11.4 | 12.4 | 11.8 | 10.9 | 7.24 | **4.69** | 1.54× | 1.54× |
| LiveJournal | 2,961 | 33.1 | 23.5 | 27.4 | 31.2 | 35.3 | 29.4 | 27.5 | 33.0 | **20.2** | 1.64× | 1.16× |
| com-orkut | 3,088 | 47.7 | 31.8 | 47.5 | 45.9 | 49.7 | 32.2 | 38.6 | 90.7 | **26.3** | 3.44× | 1.21× |
| rmat22 | 1,839 | 32.6 | 29.9 | 32.8 | 30.5 | 32.2 | 32.5 | 29.5 | 52.9 | **21.0** | 2.52× | 1.41× |
| rmat23 | 4,421 | 67.6 | 62.9 | 68.0 | 65.3 | 67.6 | 81.2 | 62.6 | 126.6 | **46.2** | 2.74× | 1.36× |

"vs fastest other GPU method" takes, for each graph, the fastest of GPU-BF, Gunrock and all six fixed-parameter settings.

## Fixed-parameter baselines: no single setting suits every graph

- **Δ-stepping:** Δ=2 is faster on all road graphs; Δ=1 on most social graphs. The worse of its two settings is up to 1.50× slower.
- **p-stepping:** p=2^20 is up to **7.4×** slower than p=2^16 on road graphs (USA-road 3,952 vs 531 ms), but faster on several social graphs.
- **Hetero-SSSP:** picks its starting Δ from the probe and re-tunes it every bucket.
  - Starting from any Δ in a 32× range, its time varies by at most 7% (roadNet-CA) and 0.5% (USA-road).
  - With Δ held fixed from the same starts, the time varies 2.5× (sweep4).

## Beyond GPU memory: state-of-the-art out-of-core systems (ooct3)

Same in-memory R-MAT graphs, same source, and the same integer weights round(1000·w), because Subway and HyTGraph need integer weights. Each system is timed with its own timer; loading and format conversion are excluded for all. Every result is certified.

| graph | edges | all in GPU (ours) | **Hetero-SSSP hybrid (ours)** | EMOGI (VLDB'21) | Subway (EuroSys'20) | HyTGraph (ICDE'23) | ours vs best other |
|---|---|---|---|---|---|---|---|
| rmat25 | 1.05 B | 215 | **228** | 925 | 1,154 | 613 | **2.69×** |
| rmat26 | 2.10 B | 415 | **441** | 1,891 | 2,413 | 1,402 | **3.18×** |
| rmat27 | 4.22 B | does not fit | **1,150** | 3,344 | 9,179 | 2,185 | **1.90×** |

**How the hybrid layout works.** The GPU holds the **shortest** adjacency lists, up to 50% of the edges on rmat27, and the longest lists stay in pinned host memory, read over PCIe (zero-copy).
- For a given GPU budget the same number of bytes crosses PCIe whichever lists stay on the host. But a short list wastes most of a PCIe request, while a long list streams in full 128-byte requests.
- On rmat27 the host keeps 377 K lists (mean 5,600 edges) instead of 31.5 M lists (mean 67) with a vertex-id split.
- Host lists shorter than 512 edges are read whole; longer ones keep the light/heavy split.

**rmat27 design ablation (s):**

| which lists stay on the host | ours: whole if < 512 edges | always split light/heavy | always read whole |
|---|---|---|---|
| **shortest on GPU (degree-aware, ours)** | **1.15** | 1.15 | 1.28 |
| vertex-id prefix | 1.69 | 2.38 | 1.85 |
| all in host memory (zero-copy) | 3.04 | 4.41 | 3.01 |

- Under the same 512-edge rule, degree-aware placement is 1.47× faster than the vertex-id split. The first out-of-core run (ooct1: vertex-id split, every host list split) took 2.26 s, so the final design is 1.96× faster.
- The same engine with Unified Memory took 1,158 s on rmat27 (ooc4).
- With the graph fully in GPU memory, EMOGI's own GPU-memory mode takes 276 ms on rmat25 vs our 215 ms.

**Patches to the external systems** (third_party/ooc/PATCHES.md):
- **Subway:** two 32-bit bugs fixed. One allocated more than GPU memory at rmat27; the other dropped active vertices.
- **HyTGraph:** build fixes, plus an in-memory loader and the certificate hook.
- **EMOGI:** we use its `sssp.cu` (uint32 weights) unmodified. Its `sssp_float.cu` variant has a broken float atomicMin, and even after fixing it, it missed ~0.003% of vertices.

## What is timed (poster footnote)

- **Hetero-SSSP:** topology probe (0.06–0.25 ms) + solve, with the graph already in GPU memory (hybrid: already split between GPU and pinned host memory).
- **Gunrock:** its own enact timer, graph already in GPU memory.
- **Baselines:** same harness, graph store, edge weights and sources as Hetero-SSSP, all with Gunrock-style block-mapped load balancing.
- **Excluded for all methods:** file I/O and building the graph on the GPU.
- **One-time preprocessing, excluded:** Hetero-SSSP sorts each adjacency list by weight once per graph (16 CPU threads).
  - Cost: 2–34 ms on road graphs, 0.3–152 ms on p2p/web/wiki/LiveJournal, 377–803 ms on com-orkut and R-MAT.
  - It is reused by every query on that graph.
  - On road graphs it pays for itself within the first query, against Gunrock and against the fastest baseline.
  - On rmat23 it pays for itself after about 10 queries against Gunrock and about 49 against the fastest baseline (p-stepping 2^20).
  - The degree-aware hybrid split of rmat27 takes 4.0 s (host plan + copy to GPU), like a graph load.
- **Weights:** U[0.1, 1), a deterministic hash of the edge, identical for all methods (out-of-core comparison: round(1000·w)).
- **Sources:** 4 per graph (1 for the out-of-core comparison), fixed seed, the same for all methods.

## How Hetero-SSSP picks its strategy (from the probe)

| | road graphs | social / web / R-MAT |
|---|---|---|
| starting Δ | 16 · w̄ / avg degree | w̄ · min(0.75, 4/√avg degree) |
| Δ re-tuned each bucket | shrink ×0.8 above 3.0 re-processing, grow ×1.25 below 2,048 vertices/pass | same, thresholds 1.5 and 32,768 |
| light/heavy deferral | off | on |
| degree-1 leaf pruning | off | on if ≥ 20% of sampled vertices are leaves |
| executor | persistent kernel almost always | wide launches for big frontiers and splits, persistent kernel otherwise |
| graphs < 2 M edges | persistent kernel only | persistent kernel only |
| graph larger than GPU memory | shortest lists on the GPU, longest in host memory; host lists < 512 edges read whole | same |

## Ablations (slowdown when a component is removed, geo-mean, run 7)

| component removed | road | social |
|---|---|---|
| persistent cooperative kernel | 2.11× | 1.15× |
| wide executor | 0.97× | 1.09× |
| 3-tier dispatch (+ hub tier) | 1.10× | 4.52× |
| Δ adaptation (fixed Δ) | 1.33× | 1.03× |
| probe's deferral choice reversed | 1.04× | 1.14× |
| probe's leaf-pruning choice reversed | 1.06× | 1.06× |
| p-stepping windows instead of Δ | 5.19× | 1.42× |

## Figures in this folder

- **`fig_time_road`, `fig_time_social`:** per-graph times, labelled with the speedup over Gunrock.
- **`fig_speedup_gunrock`:** speedup over Gunrock.
- **`fig_speedup_fixed`:** speedup over Gunrock and over each fixed-parameter baseline at its best common setting.
- **`fig_ooc_tools`:** Hetero-SSSP vs EMOGI / Subway / HyTGraph on rmat25–27.
- **`fig_ooc_ablation`:** rmat27 placement × host-list rule, with the HyTGraph and EMOGI lines.
- **`fig_sweep_delta`:** adaptive vs fixed Δ from the same start.
- **`fig_ablation`:** ablations.
- **`fig_trace_*`:** Δ and frontier per bucket for six graphs.
- **`table_main.tex`, `table_speedup.tex`, `table_ooc.tex`:** LaTeX tables (booktabs).
