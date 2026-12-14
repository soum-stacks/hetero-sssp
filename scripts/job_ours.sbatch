#!/bin/bash
#SBATCH --job-name=hsssp_ours
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ours_%j.out
#SBATCH --error=logs/ours_%j.err
# Hetero-SSSP + ablations + in-harness baselines (GPU-BF, fixed-parameter Delta-stepping,
# Delta*-stepping and p-stepping over a parameter grid, CPU Dijkstra) on every graph;
# every result certified exact. A setting slower than MAXRUN s per run is timed once. Rows are appended
# per graph, so unfinished graphs can be resumed:  ONLY="g1 g2" sbatch scripts/job_ours.sbatch
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh; print_env
ensure_bin || exit 1
pick_local || exit 1
OUT="$RESULTS/${OUTNAME:-run_${SLURM_JOB_ID:-local}}"; mkdir -p "$OUT"
RUNS=${RUNS:-3}; NSRC=${NSRC:-4}
METHODS=${METHODS:-hetero,hetero-nopersist,hetero-nowide,hetero-nodefer,hetero-notier,hetero-noleaf,hetero-leaf,hetero-defer,hetero-fixed,hetero-p,bf,nearfar,dstar,pstep,dijkstra}
nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1
for e in "${GRAPHS[@]}"; do
    IFS='|' read -r name kind spec file <<< "$e"
    graph_selected "$name" || continue
    echo "================ $name  ($(date +%T))"
    G="$(stage_graph "$name" "$kind" "$spec" "$file")" || { echo "[ours] $name: staging failed"; continue; }
    timeout ${GRAPH_TIMEOUT:-3000} "$BIN" --graph "$G" --sources "$NSRC" --export-sources "$SRCDIR/$name.src" \
        --runs "$RUNS" --warmup 1 --max-run-s "${MAXRUN:-5}" --methods "$METHODS" --csv "$OUT/ours.csv" --trace "$OUT/trace_$name.csv" --tag incore \
        2>&1 | tee "$OUT/log_$name.txt"
    rm -f "$G"          # free local space as we go
done
python3 scripts/summarize.py "$OUT" > /dev/null 2>&1 || true
echo "results in $OUT"
