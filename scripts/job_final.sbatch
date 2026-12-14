#!/bin/bash
#SBATCH --job-name=hsssp_final
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/final_%j.out
#SBATCH --error=logs/final_%j.err
# Build -> full comparison (ours + ablations + fixed-parameter baselines; Gunrock rows and the
# Gunrock cross-check reused from runs 1-2: same graphs, weights, sources, unchanged Gunrock
# code) -> parameter sweep (skip with SWEEP=0)
# Baselines use ONE setting for every graph: NearFar/Delta* with Delta in {1,2}, p-stepping with
# p in {2^16, 2^20} (main.cu defaults; --base-scales k1,k2 switches back to the per-graph grid)
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs results data
source scripts/env.sh; print_env
SRCSUM=$(cat src/*.cu src/*.cuh src/*.hpp src/*.h | md5sum | cut -c1-32)
rm -f data/.build_ok
ensure_bin || exit 1
echo "$SRCSUM" > data/.build_ok
OUT=${OUTNAME:-run5}; mkdir -p "results/$OUT"
# Gunrock (unchanged code, same graphs/weights/sources) and its cross-check are reused from earlier runs
[ -f results/run1/gunrock.csv ] && [ ! -f "results/$OUT/gunrock.csv" ] && cp results/run1/gunrock.csv "results/$OUT/"
for f in gunrock_check.csv gunrock_check_log.txt; do
    [ -f "results/run2/$f" ] && [ ! -f "results/$OUT/$f" ] && cp "results/run2/$f" "results/$OUT/"
done
echo "######## OURS $(date)";  OUTNAME=$OUT bash scripts/job_ours.sbatch
if [ ! -f "results/$OUT/gunrock_check.csv" ]; then
    echo "######## GUNROCK CROSS-CHECK $(date)"; OUTNAME=$OUT bash scripts/gunrock_check.sh
fi
if [ "${SWEEP:-1}" != "0" ]; then
    echo "######## SWEEP $(date)"; OUTNAME=${SWEEPNAME:-sweep4} bash scripts/job_sweep.sbatch
fi
python3 scripts/summarize.py "results/$OUT"
echo "######## DONE $(date)"
