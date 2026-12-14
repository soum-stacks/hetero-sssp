# Results

The final runs behind the reported numbers. Each folder has a `summary.md` (tables made by `scripts/summarize.py`),
the raw CSVs and the console logs.

| Folder | What it backs | Main files |
|---|---|---|
| `run7/` | In-core comparison on 12 graphs: times, speedups over Gunrock and every fixed-setting baseline, ablations, Gunrock cross-check, per-pass traces | `summary.md`, `ours.csv`, `gunrock.csv`, `gunrock_check.csv`, `trace_<graph>.csv`, `log_<graph>.txt` |
| `ooct3/` | Out-of-core comparison with EMOGI, Subway and HyTGraph on rmat25–27, and the rmat27 placement ablation | `summary.md`, `ooc_tools.csv`, `log_rmat2*_<system>.txt`, `src_rmat2*.txt` |
| `ooc4/` | The same engine with CUDA Unified Memory and all-zero-copy memory (rmat27 Unified Memory: 1,158 s) | `summary.md`, `ooc.csv` |
| `sweep4/` | Sensitivity sweeps: starting Δ (adaptive vs fixed), thresholds, blocks per SM | `summary.md`, `sweep.csv` |

- Times are in ms: for in-core runs, the mean over 4 sources of the median of 3 runs after one warm-up; out-of-core runs use one source.
- Every row has a `verified` column: 1 means the distances passed the optimality certificate.
- Hetero-SSSP's time includes its topology probe. The one-time weight sort of the adjacency lists is excluded and
  reported as `presort_ms` in the `note` column of `run7/ours.csv`.
- Cluster user names in log paths are replaced by `<user>`.
