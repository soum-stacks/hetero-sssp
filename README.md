# Hetero-SSSP: Topology-Aware and Phase-Adaptive GPU–CPU Hybrid Shortest Paths

Hetero-SSSP is a single-source shortest path (SSSP) engine for NVIDIA GPUs. Before searching, it spends a fraction of a
millisecond looking at the graph (a small CPU probe) and picks a strategy that suits it: road maps with long, thin paths
and social or web graphs with short paths and huge hubs need opposite settings. While it searches, it keeps re-tuning the
bucket width Δ from the work it measures, matches threads to vertex degree, and runs thousands of small steps inside one
persistent GPU kernel. Graphs larger than GPU memory are split by degree: the short adjacency lists go to the GPU and the
long ones stay in pinned CPU memory, read over PCIe. Every distance it returns is checked exact by an optimality certificate.

## Key results

One NVIDIA RTX A5000 (24 GB), CUDA 11.8. 12 graphs (5 road, 7 social/web/R-MAT); per graph, the mean over 4 sources of the
median of 3 runs. Every baseline uses one setting for all graphs (no per-graph tuning). Every result of every method was
certified exact. Details: [`results/`](results/), [`docs/report/hetero_sssp_report.pdf`](docs/report/hetero_sssp_report.pdf).

| Hetero-SSSP compared with | Speedup (geo-mean, 12 graphs) | Faster on |
|---|---|---|
| Gunrock v2.0 (essentials) | **3.25×** (1.33× web-Google … 16.5× USA road map) | 12/12 |
| Δ-stepping, Δ = 1 / 2 | 2.22× / 2.17× | 12/12 |
| Δ*-stepping, Δ = 1 / 2 | 2.70× / 2.64× | 12/12 |
| p-stepping, p = 2¹⁶ / 2²⁰ | 2.63× / 3.87× | 12/12 |
| GPU Bellman-Ford | 3.78× | 12/12 |
| fastest other GPU method on each graph | 1.89× (road 3.0–3.5×, social/web/R-MAT 1.09–1.54×) | 12/12 |
| CPU Dijkstra | 53× | 12/12 |

**Graphs larger than GPU memory** (rmat27: 134 M vertices, 4.2 B edges, 34 GB, on a 24 GB GPU; one source; integer
weights for all systems; each system timed by its own timer):

| System | Time per query |
|---|---|
| **Hetero-SSSP (degree-aware GPU/CPU split)** | **1.15 s** |
| HyTGraph (ICDE'23) | 2.19 s (1.90× slower) |
| EMOGI (VLDB'21) | 3.34 s (2.91× slower) |
| Subway (EuroSys'20) | 9.18 s (8.0× slower) |
| Hetero-SSSP on CUDA Unified Memory | 1,158 s |

Gunrock cannot load rmat27 (more than 2³¹ edges). On rmat25 and rmat26, which still fit, Hetero-SSSP is 2.69× and 3.18×
faster than the best of the three out-of-core systems.

## How it works

- **Topology probe (CPU, 0.06–0.25 ms):** a BFS bounded to depth 20 or 4,096 vertices plus 2,048 sampled vertices and edges
  classifies the graph as road-like or social-like and sets the starting Δ, the deferral and leaf-pruning choices and the
  executor thresholds.
- **Adaptive Δ windows:** a Δ*-stepping-style window [lo, lo + Δ) over weight-sorted adjacency lists; light edges are relaxed
  inside the window, heavy edges once when it closes; Δ shrinks ×0.8 when work is repeated and grows ×1.25 when the GPU is
  under-filled.
- **Degree tiers:** hubs (≥ 32 K edges) are cut into 2,048-edge chunks shared by the whole grid; vertices with ≥ 512 edges
  get a block, ≥ 32 a warp, and the rest are packed edge-parallel with a block-wide prefix sum.
- **Phase-adaptive execution:** small passes run inside one persistent cooperative kernel (no launches, no host round trips);
  large frontiers switch to wide kernel launches, with hysteresis.
- **Degree-aware GPU/CPU memory:** for graphs larger than GPU memory, the shortest lists are copied to the GPU and the
  longest stay in pinned host memory, read zero-copy over PCIe in full 128-byte requests.
- **Optimality certificate:** after every run, d(s) = 0, no edge can be relaxed, and every reached vertex has a tight
  in-edge; this proves the distances exact and is applied to every method, including the external systems.

## Repository layout

```
hetero-sssp/
├── src/                 engine (engine.cuh, sssp_control.h, probe.hpp), driver (main.cu), baselines, graph I/O,
│                        drivers for the external out-of-core systems (emogi_hsg.cu, subway_hsg.cu, ext_*)
├── tests/               CPU simulation of the pass/bucket state machine vs Dijkstra; hybrid placement test
├── scripts/             SLURM jobs, data download, Gunrock and out-of-core tool setup, summarize.py
├── plots/               make_plots.py: figures and LaTeX tables from results/
├── results/             final runs behind the reported numbers (see results/README.md)
├── docs/
│   ├── cluster_guide.md implementation notes and how to run everything on a SLURM GPU cluster
│   ├── figures/         poster figures (PNG + PDF), poster_numbers.md, LaTeX tables
│   ├── report/          plain-language report (LaTeX source + PDF)
│   └── slides/          lightning-talk slides
├── third_party/ooc/     PATCHES.md and patches for EMOGI, Subway, HyTGraph (sources fetched by script)
├── data/                graphs are downloaded here (not in the repository)
└── Makefile
```

## Requirements

- NVIDIA GPU; the default build targets `sm_86` (RTX A5000). Use `make ARCH=sm_80` (or your GPU's value) otherwise.
- CUDA 11.8 or newer, gcc 8.5 or newer with OpenMP.
- Python 3 with matplotlib for `plots/` and `scripts/summarize.py`.
- For the comparisons: Gunrock v2.0.0 (`scripts/setup_gunrock.sh`, needs CMake ≥ 3.24, which the script can install),
  and EMOGI / Subway / HyTGraph (`scripts/fetch_ooc_tools.sh` then `scripts/setup_ooc_tools.sh`).

## Build and test

```bash
make                    # bin/hetero_sssp   (ARCH=sm_86 by default)
make test               # CPU simulation of the state machine against Dijkstra (no GPU needed)
make test-hybrid        # unit test of the degree-aware GPU/CPU placement plan
```

## Quick run

```bash
./bin/hetero_sssp --graph data/cache/roadNet-CA.hsg --methods hetero,bf --sources 2 --runs 3
./bin/hetero_sssp --graph rmat:27:16 --mem hybrid,zerocopy --methods hetero --sources 1   # R-MAT generated in memory
./bin/hetero_sssp --help                                                                 # all options and ablation switches
```

## Getting the graphs

The graphs are not stored in the repository. `scripts/download_data.sh` downloads the SNAP graphs and the DIMACS USA road
networks into `data/raw/` (about 1.4 GB compressed; needs internet, so run it on a login node); the job scripts unpack
them and build binary caches on the compute node's local disk. R-MAT graphs (`rmat:<scale>:<edge factor>`) are generated
in memory. See [`data/README.md`](data/README.md).

## Reproducing the results

[`docs/cluster_guide.md`](docs/cluster_guide.md) walks through the SLURM workflow (`scripts/submit_all.sh`), the external
tools, what is timed and how the summaries are produced. The figures are regenerated with

```bash
python plots/make_plots.py results/run7 results/sweep4 results/ooct3 -o figs
```

The external out-of-core systems are not included: `scripts/fetch_ooc_tools.sh` clones them at the tested commits and
applies the small patches listed in [`third_party/ooc/PATCHES.md`](third_party/ooc/PATCHES.md). Cluster compute nodes
usually have no internet access, so run it on a login node or a laptop first.

## Documents

- Report: [`docs/report/hetero_sssp_report.pdf`](docs/report/hetero_sssp_report.pdf) (source in `docs/report/`)
- Figures and numbers: [`docs/figures/`](docs/figures/), [`docs/figures/poster_numbers.md`](docs/figures/poster_numbers.md)
- Lightning-talk slides: [`docs/slides/`](docs/slides/)

## Authors

Soumi Sharma, Moupriya Samanta, Sathish S Vadhiyar
Department of Computational and Data Sciences, Indian Institute of Science, Bangalore

## How to cite

Soumi Sharma, Moupriya Samanta and Sathish S Vadhiyar. *Hetero-SSSP: Topology-Aware and Phase-Adaptive GPU–CPU Hybrid
Shortest Paths.* Poster, HiPC 2026.

## License

To be added. The external systems fetched by `scripts/fetch_ooc_tools.sh` keep their own licences (Subway: MIT;
HyTGraph: Apache-2.0; EMOGI: none stated upstream).
