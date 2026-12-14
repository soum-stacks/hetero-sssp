# Hetero-SSSP: implementation notes and cluster guide

This guide describes what the engine does, the methods it is compared with, and how the results in `results/`
were produced on a SLURM GPU cluster (the CDS teaching cluster at IISc: RTX A5000 nodes, CUDA 11.8, gcc 8.5).
Replace the placeholders `<user>`, `<cluster-login-host>`, `<slurm-account>`, `<partition>` and `<your project folder>`
with your own values.

---------------------------------------------------------------------------
## 1. What the new engine does

It keeps the proposal's ideas and makes each one real.

| Proposal idea | v4 implementation |
|---|---|
| 3.1 Topology probe → kernel dispatch | Per source: a bounded BFS (depth ≤ 20, ≤ 4096 vertices) plus 2048 sampled degrees and weights. It costs **0.1–0.3 ms, and that time is included in every Hetero-SSSP number**. The graph is classified **ROAD** or **SOCIAL**, which sets the initial Δ, the parallelism floor and the executor thresholds. |
| 3.4 Warp-cooperative relaxation | **Three tiers fused in one kernel** (Merrill et al.): block-per-vertex (deg ≥ 512), warp-per-vertex (deg ≥ 32), and a **scan-based gather** for small vertices (perfect balance, coalesced loads). A 4th **grid-cooperative tier** handles extreme hubs (deg ≥ 32K) by splitting them across all blocks. No hashing, so results are exact. |
| 3.3 Phase-adaptive hybrid execution | Large frontiers (EARLY) run as throughput-oriented **wide BSP launches**. Small frontiers (LATE, and road graphs almost always) run inside **one persistent cooperative kernel** that executes thousands of passes with only `grid.sync()`: no kernel launches and no host round trips. Hysteresis switching between the two; since run 3 the persistent kernel also hands over before a large bucket-end split (run 2 showed a heavy split over ~3M settled vertices running on the persistent kernel's few blocks). The per-iteration launch-and-sync cost is exactly where Gunrock spends its time on high-diameter graphs. |
| 3.2 Adaptive Δ and p | The probe sets Δ0 (road: 16·w̄/avg-degree; social: w̄·min(0.75, 4/√avg-degree)) and the parallelism floor p (road 2048, social 32768 vertices per pass). After every bucket Δ is re-tuned from what was measured: ×0.8 if redundancy (vertex re-processing per settled vertex) exceeds 3.0 on road graphs / 1.5 on social graphs, ×1.25 if the average frontier per pass < p. So p acts as a parallelism target, not a fixed window. The fixed-count p-stepping window (`Hetero-PMode`) was slower than Δ-mode on 6 of the 7 social graphs in run 1 (tied on rmat23), so it is kept only as an ablation. |
| 3.5 Relaxed synchronisation | No global barrier between relaxations inside a pass (chaotic relaxation with `atomicMin`). The persistent executor removes the host from the loop. |
| new: light/heavy deferral | Every adjacency list is **sorted by weight**. Inside a bucket only edges with `d[u]+w < hi` are relaxed (early break / binary search). The heavy remainder is relaxed **exactly once** after the bucket settles (Meyer–Sanders), so each edge is relaxed about once even with adaptive Δ. |
| new (run 7): degree-aware hybrid memory | For graphs larger than GPU memory (`--mem hybrid`), the **shortest** adjacency lists are copied to the GPU until the budget is full, and the longest stay in pinned host memory, read over PCIe (zero-copy). For a given budget the bytes crossing PCIe are the same whichever lists stay on the host. A short list, though, costs a whole PCIe request for a few edges, while a long one streams in full 128-byte requests. On rmat16 at a 52% budget the host keeps 1,398 lists (mean 624 edges) instead of 22,442 (mean 39) with the earlier vertex-id prefix split. Host reads are 128-byte aligned, and host lists shorter than 512 edges (the block tier) are read **whole** in the light pass: no light/heavy boundary search and no second partial read over PCIe. Longer host lists keep the split. On rmat27 (ooct2, 34 GB, half on the GPU) this placement cut the time from 2,257 ms (ooct1) to 1,149 ms, vs HyTGraph 2,184 ms. Ablations: `--mem hybrid-prefix`, `--methods hetero-hostdefer` (always split), `hetero-hostfull` (always whole). |
| new: leaf pruning | On undirected graphs a vertex of degree 1 can only be reached through its single edge, so its first distance is final. It is written but never queued. It adds a dependent load to every update, so the probe enables it only on social graphs where at least 20% of the sampled vertices are leaves (wiki-Talk, LiveJournal, R-MAT). `Hetero-noLeaf` / `Hetero-forceLeaf` are the ablations. |
| new (run 4): probe-selected strategy | Road graphs run without light/heavy deferral (it costs an extra pass in each of thousands of buckets; −4…13% in run 3); social graphs keep it (it cuts edge re-relaxation, e.g. com-orkut 1.17 → 1.01 relaxations per edge). Graphs under 2M edges run entirely in the persistent kernel. |
| new (run 4): edge-balanced hub tier | Hubs above 32K edges (wide executor) are cut into 2048-edge chunks by one warp per hub and processed concurrently by the whole grid. Before, hubs were taken one after another with a serial binary search per hub per block, which was slow on R-MAT (hundreds of hubs). |
| new: exact light/heavy split in the warp and block tiers | A warp-cooperative 32-ary search finds where an adjacency list crosses the bucket bound, so each pass loads exactly the edges it relaxes. Before run 3 these tiers scanned in 32/256-edge chunks and loaded up to 31/255 edges past the boundary per vertex per pass (~25% extra edge traffic on com-orkut). |
| Hybrid CPU–GPU (out-of-core) | Adjacency is split between VRAM and **pinned host memory read over PCIe (zero-copy)** with warp-coalesced access: degree-aware by default (row above); the earlier vertex-id split is kept as `--mem hybrid-prefix`. The 64-bit CSR handles graphs with more than 2³¹ edges. The CPU does the probe, the control loop in wide mode, and graph construction. |

**Correctness.** Every (method, source) result is checked by a parallel **optimality certificate**:

* `d[src] = 0`;
* `d[v] ≤ d[u]+w` on every edge;
* every reached vertex has a tight in-edge.

This is equivalent to exact agreement with Dijkstra and runs in O(m), so it works on billion-edge graphs. The first source of every graph is also compared exactly against Dijkstra.

I validated the pass/bucket state machine on the CPU (`tests/core_sim.cpp`): 702/702 randomised runs match Dijkstra exactly across all modes, with and without leaf pruning. The warp boundary search was checked against a linear scan on 50,000 cases. The GPU kernels compile cleanly for sm_86 (persistent kernel: 64 registers, no spills). Run 1 on the cluster certified every result exact. If anything is off, the certificate prints `WRONG` and the summary says `FAILED certification`.

---------------------------------------------------------------------------
## 2. Methods compared (all on the same graph, weights and sources)

| Name in CSV | What it is |
|---|---|
| `Hetero-SSSP` | ours, full system |
| `Hetero-noPersist / -noWide / -noDefer / -noTier / -noLeaf / -fixedDelta / -PMode` | ablations (proposal §4.3) |
| `GPU-BF` | data-driven frontier Bellman-Ford (advance + dedup filter): the same algorithm as Gunrock's SSSP |
| `NearFar-Delta(D=1)`, `(D=2)` | fixed-parameter Δ-stepping, near/far piles (Meyer–Sanders; GPU design of Davidson et al. IPDPS'14), the **same Δ for every graph** |
| `DeltaStar(D=1)`, `(D=2)` | fixed-parameter Δ\*-stepping (Dong et al. SPAA'21), window [min, min+Δ), same Δ for every graph |
| `PStep(p=65536)`, `(p=1048576)` | fixed-parameter ρ/p-stepping (Dong et al. SPAA'21), extracts the ~p closest frontier vertices each step, same p for every graph |
| `Dijkstra-CPU` | sequential binary-heap Dijkstra (reference) |
| `Gunrock` | Gunrock essentials **v2.0.0** `sssp` (installed by `scripts/setup_gunrock.sh`) |
| out-of-core: `--mem device / hybrid / hybrid-prefix / zerocopy / uvm` | same algorithm with adjacency in VRAM / split by degree (ours) / split by vertex-id prefix (ablation) / all host (EMOGI-style) / CUDA Unified Memory |
| `EMOGI` | the original EMOGI code (VLDB'21, `sssp.cu`: uint32 weights), zero-copy `UVM_DIRECT`, its best `COALESCE_CHUNK` kernel (`bin/emogi_hsg`) |
| `Subway` | the original Subway code (EuroSys'20), `sssp-async` with active-subgraph transfer (`bin/subway_hsg`) |
| `HyTGraph` | the original HyTGraph code (ICDE'23), `hybrid_sssp` with hybrid zero-copy / explicit transfer |

**Fair baselines.**
* Every in-harness baseline expands edges with the same load balancing as Gunrock's SSSP (`advance<block_mapped>`): a block takes 256 frontier vertices, prefix-sums their degrees and walks their edges together. Before run 2 they were thread-per-vertex, which made them about 20× slower than Gunrock on hub-heavy graphs (wiki-Talk). That was a strawman.
* **Fixed parameters (default since run 6).** NearFar and Δ\* run with one absolute Δ for every graph, Δ = 1 and Δ = 2. p-stepping runs with p = 2^16 and 2^20. Nothing is tuned per graph. The main table uses Δ = 1 and p = 2^16. The speedup table has one column per setting, with geo-mean and "faster on n/12" rows. Weights are in [0.1, 1] (w̄ ≈ 0.55), so Δ = 1 ≈ 1.8 w̄ and Δ = 2 ≈ 3.6 w̄.
* Hetero-SSSP gets no per-graph tuning: its Δ comes from the probe and adapts at run time.
* The earlier per-graph grid is still available with `--base-scales 0.125,...,32` (Δ = k·w̄) and `--p-values`. It gave run 5's "oracle setting per graph" view.

**About Gunrock.** Gunrock's SSSP (essentials v2.0.0, `include/gunrock/algorithms/sssp.hxx`) is frontier Bellman-Ford with a block-mapped advance. It has no Δ buckets. So it is expected to beat Δ-stepping on low-diameter social graphs and to lose to it on road networks, where Bellman-Ford needs thousands of frontier iterations and re-relaxes many vertices. Run 1 shows exactly that. `scripts/gunrock_check.sh` runs Gunrock's **unmodified** example binary (`build/bin/sssp`, with its own `--validate`) next to our driver on the same graph, weights and source. Its result is in `gunrock_check.csv` and the summary.

Why Gunrock v2.0.0: v2.1.0's `sssp` binary runs the DAWN algorithm by default, and the current `main`/v2.2 adds an AMD/HIP build mode. v2.0.0 is the last NVIDIA-only release whose example runs Gunrock's standard SSSP. It builds with CUDA 12 (I built it in my sandbox).

---------------------------------------------------------------------------
## 3. Run it on a SLURM cluster

### 3.1 Copy the code to the cluster (Windows PowerShell; copy straight to scratch if the home quota is small)
```powershell
cd "<your project folder>"
scp hetero-sssp.zip <user>@<cluster-login-host>:/scratch/<user>/
```
On the cluster (`ssh <user>@<cluster-login-host>`):
```bash
SCR=/scratch/<user>/hetero-sssp && echo $SCR
cd /scratch/<user> && (unzip -o hetero-sssp.zip || python3 -m zipfile -e hetero-sssp.zip .)
cd $SCR && chmod +x scripts/*.sh scripts/*.sbatch scripts/*.py && ls
```
(The zip contains a top-level `hetero-sssp/` folder. You can also `git clone` the repository instead.)

### 3.2 Cluster limits this setup is built around
* The scripts were written for an account `<slurm-account>` on partition `<partition>` that allows **2 jobs at a time (queued or running), 2 h each**. Set your own account and partition in the `#SBATCH` lines of `scripts/*.sbatch`.
* `/scratch` has a **per-user quota**, so bulky files never live there:
  * raw graphs stay gzipped in `data/raw/` (about 1.4 GB);
  * every job unpacks them and builds its binary caches on the **compute node's local disk**, deleted automatically at the end of the job;
  * Gunrock reads those caches through `sssp_hsg`. This is a small driver that calls Gunrock's own `gunrock::sssp::run` (same code as its `sssp` example). No 20 GB of text `.mtx` files are needed.
* gcc 8.5 and CUDA 11.8 on the nodes. Gunrock is built from `third_party/gunrock_offline_bundle.tar.gz` with no internet, linking `-lstdc++fs`.

### 3.3 Fetch the external tools (login node, needs internet)
Compute nodes have no internet access. Before the out-of-core comparison, fetch EMOGI, Subway and HyTGraph at the
tested commits and apply our patches (`third_party/ooc/PATCHES.md`):
```bash
bash scripts/fetch_ooc_tools.sh
```
Gunrock is installed by `scripts/setup_gunrock.sh`. It uses `third_party/gunrock_offline_bundle.tar.gz` if you place
one there (not included in this repository); otherwise it needs internet once, on the login node.

### 3.4 Submit (from the project root, on the login node)
```bash
bash scripts/submit_all.sh A     # first time only: job_main (compress data, build, Gunrock) + job_extra (ours) -> results/run1
bash scripts/submit_all.sh B     # job_final (rebuild, ours + baselines -> results/run5, then sweep -> results/sweep4)
                                 # + job_ooc (out-of-core study -> results/ooc4; waits for job_final's build)
bash scripts/submit_all.sh C     # job_final with common Delta/p, no sweep -> results/run6
                                 # + job_ooc_tools: ours vs EMOGI / Subway / HyTGraph -> results/ooct1
squeue -u $USER
```
`job_final` copies `results/run1/gunrock.csv` and the Gunrock cross-check from `results/run2/` into the new run folder. Gunrock's code, the graphs, the weights and the sources (seed 42) are unchanged, so it does not need to run again.

Useful overrides (environment variables, e.g. `ONLY="roadNet-CA web-Google" sbatch scripts/job_ours.sbatch`):

* `ONLY` restricts the graphs;
* `RUNS`, `NSRC` set timed runs and sources;
* `METHODS` sets the methods;
* `SCALES` sets the out-of-core sizes.

Results are appended per graph, so a job cut off at 2 h can be resumed with `ONLY=` on the missing graphs.

### 3.5 Results
Each run writes to `results/<name>/`:

* `ours.csv`, `gunrock.csv` (+ `gunrock_log_<graph>.txt`), `ooc.csv`, `sweep.csv`, `ooc_tools.csv`: one row per (method, source), with median/min/mean ms, passes, buckets, edges relaxed, `verified` and MTEPS;
* `summary.md` / `summary_main.csv`: a ready table with speedups vs Gunrock and vs the best other GPU method;
* `trace_<graph>.csv`: per-pass frontier size, executor (wide/persistent) and window width, for the frontier-vs-iteration poster figure;
* `log_<graph>.txt`: full console output.

Regenerate the summary at any time with `python3 scripts/summarize.py results/run5 results/ooc4 results/sweep4`.

### 3.6 Copy results back (PowerShell) and make poster figures
```powershell
scp -r <user>@<cluster-login-host>:/scratch/<user>/hetero-sssp/results .\results
scp -r <user>@<cluster-login-host>:/scratch/<user>/hetero-sssp/logs    .\logs
pip install matplotlib
python plots\make_plots.py results\run5 results\ooc4 results\sweep4 -o figs
```
This produces `fig_time_road/social`, `fig_speedup_gunrock`, `fig_trace_<graph>`, `fig_ablation`, `fig_ooc`, `fig_sweep_*` (PNG + PDF) and `table_main.tex` (booktabs, drop-in for the poster).


---------------------------------------------------------------------------
## 4. Running the binary directly
```bash
make                                   # bin/hetero_sssp   (ARCH=sm_86 default)
./bin/hetero_sssp --graph data/cache/roadNet-CA.hsg --methods hetero,bf --sources 2 --runs 3
./bin/hetero_sssp --graph rmat:27:16 --mem hybrid,zerocopy --methods hetero --sources 1
./bin/hetero_sssp --help               # all options (tuning knobs, ablation switches, exports)
make test                              # CPU simulation of the state machine vs Dijkstra
```

---------------------------------------------------------------------------
## 5. Notes on measurement

* Speedups are whatever the CSVs say. Report the mean over sources of the median of runs.
* **What is timed.** Gunrock: its own enact timer (graph already on the GPU). Ours: the probe plus the solve loop (graph already on the GPU), so ours includes strictly more. Both exclude file I/O and building the CSR on the GPU. The one-off weight sort of the adjacency lists is a preprocessing step like Gunrock's CSR build; its cost is printed once per graph as `presort_ms` in the CSV note, for the poster footnote.
* The "hybrid CPU–GPU" part is a heterogeneous **memory** design: GPU compute over VRAM plus pinned host memory, with the CPU doing probe, control and graph management. A CPU *compute* worker for the host-resident partition (CPU threads relaxing host edges in parallel) is a natural next step if the out-of-core numbers need it.
* In `ooc.csv`, "zero-copy (EMOGI-style)" and "UVM" are our implementations of those techniques inside the same engine. Label them that way.
* `ooc_tools.csv` (job_ooc_tools) has the **original** EMOGI, Subway and HyTGraph code on the same R-MAT graphs, source and weights.
  * Subway and HyTGraph need integer weights, so every system there, ours included, uses round(w·1000).
  * Sources, commits and the small patches (build fixes, two Subway overflow/rounding bugs, the in-memory loaders) are listed in `third_party/ooc/PATCHES.md`.
  * Each system is timed with its own timer.
* Graph sizes differ from the old report table because duplicate and reciprocal edges are now removed after symmetrisation. The old loader counted every listed edge twice, so soc-LiveJournal1 now has fewer than the 138M directed edges in the old table. Use the `n`/`m` printed in the new logs.
