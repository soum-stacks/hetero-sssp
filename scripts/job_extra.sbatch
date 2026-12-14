#!/bin/bash
#SBATCH --job-name=hsssp_ours
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ours_%j.out
#SBATCH --error=logs/ours_%j.err
# Wave A, job 2: waits until job_main has compressed the data and built the
# binary, then runs Hetero-SSSP + ablations + baselines on every graph.
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs results
echo "waiting for data/.stage1_done $(date)"
for i in $(seq 1 120); do
    [ -f data/.stage1_done ] && break
    [ -f data/.stage1_failed ] && { echo "stage 1 failed, exiting"; exit 1; }
    sleep 30
done
[ -f data/.stage1_done ] || { echo "timed out"; exit 1; }
OUTNAME=${OUTNAME:-run1} bash scripts/job_ours.sbatch
echo "######## DONE $(date)"
