#!/bin/bash
#SBATCH --job-name=hsssp_gunrock
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gunrock_%j.out
#SBATCH --error=logs/gunrock_%j.err
# Gunrock essentials v2.0.0 SSSP (driver sssp_hsg: Gunrock's own sssp::run on the
# same graph/weights; sources = same deterministic pick as hetero_sssp).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh; print_env
ensure_bin || exit 1
[ -x "$GUNROCK_HSG" ] || bash scripts/setup_gunrock.sh || { echo "Gunrock unavailable"; exit 1; }
pick_local || exit 1
OUT="$RESULTS/${OUTNAME:-run_${SLURM_JOB_ID:-local}}"; mkdir -p "$OUT"
for e in "${GRAPHS[@]}"; do
    IFS='|' read -r name kind spec file <<< "$e"
    graph_selected "$name" || continue
    echo "================ $name  ($(date +%T))"
    G="$(stage_graph "$name" "$kind" "$spec" "$file")" || { echo "[gunrock] $name: staging failed"; continue; }
    timeout ${GRAPH_TIMEOUT:-1800} "$GUNROCK_HSG" --graph "$G" --sources "${NSRC:-4}" --runs "${RUNS:-3}" --warmup 1 \
        --csv "$OUT/gunrock.csv" --tag incore 2>&1 | tee "$OUT/gunrock_log_$name.txt"
    rm -f "$G"
done
python3 scripts/summarize.py "$OUT" > /dev/null 2>&1 || true
echo "results in $OUT"
