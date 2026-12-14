# Data

Graphs are not stored in the repository. Download them with

```bash
bash scripts/download_data.sh      # needs internet: run it on a login node
```

It saves the SNAP graphs (roadNet-CA, roadNet-TX, p2p-Gnutella31, web-Google, wiki-Talk, soc-LiveJournal1, com-orkut)
and the DIMACS USA road networks (USA-road-d.W, .CTR, .USA) as compressed files in `data/raw/` (about 1.4 GB). The source
vertices used for each graph are written to `data/src/` by `scripts/job_ours.sbatch` (fixed seed). The job scripts unpack the graphs and build binary `.hsg` caches on the compute node's
local disk. R-MAT graphs are generated in memory from `rmat:<scale>:<edge factor>`.
