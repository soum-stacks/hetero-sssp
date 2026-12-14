#!/bin/bash
#SBATCH --job-name=hsssp_main
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/main_%j.out
#SBATCH --error=logs/main_%j.err
# Wave A, job 1:  compress raw data -> build hetero_sssp -> build Gunrock -> run Gunrock
# (job_extra waits for data/.stage1_done, written once the binary is built)
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs results data
source scripts/env.sh; print_env
rm -f data/.stage1_done data/.stage1_failed
echo "######## RAW DATA $(date)"; bash scripts/download_data.sh
echo "######## BUILD $(date)";    ensure_bin || { touch data/.stage1_failed; exit 1; }
touch data/.stage1_done
echo "######## GUNROCK BUILD $(date)"
[ -x "$GUNROCK_HSG" ] || bash scripts/setup_gunrock.sh || { echo "GUNROCK BUILD FAILED"; exit 1; }
echo "######## GUNROCK RUNS $(date)"
OUTNAME=${OUTNAME:-run1} bash scripts/job_gunrock.sbatch
echo "######## DONE $(date)"
