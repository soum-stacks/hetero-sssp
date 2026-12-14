#!/bin/bash
# Written for a SLURM account that allows at most 2 jobs (queued or running), 2 h each.
# Set your own partition in the #SBATCH lines of scripts/*.sbatch (the scripts use "iss").
#   bash scripts/submit_all.sh A   first-time setup: compress data, build, Gunrock runs + ours (results/run1)
#   bash scripts/submit_all.sh B   rebuild, full comparison (results/run5) + sweep (results/sweep4),
#                                  and the out-of-core study (results/ooc4)
#   bash scripts/submit_all.sh C   rebuild, main comparison with ONE common Delta/p for all graphs
#                                  (results/run6, no sweep) and Hetero-SSSP vs EMOGI / Subway /
#                                  HyTGraph out-of-core systems (results/ooct1)
#   bash scripts/submit_all.sh D   same as C with the degree-aware hybrid placement and the EMOGI
#                                  atomicMin fix -> results/run7 and results/ooct2
#   bash scripts/submit_all.sh E   out-of-core systems only (host lists < 512 edges read whole,
#                                  EMOGI's integer sssp.cu + variants) -> results/ooct3
cd "$(dirname "$0")/.."
mkdir -p logs results
if [ "${1:-B}" == "A" ]; then
    sbatch scripts/job_main.sbatch
    sbatch scripts/job_extra.sbatch
elif [ "$1" == "E" ]; then
    sbatch --export=ALL,OUTNAME=${OOCTNAME:-ooct3} scripts/job_ooc_tools.sbatch
elif [ "$1" == "D" ]; then
    sbatch --export=ALL,OUTNAME=${RUNNAME:-run7},SWEEP=0 scripts/job_final.sbatch
    sbatch --export=ALL,OUTNAME=${OOCTNAME:-ooct2},WAIT_BUILD=1 scripts/job_ooc_tools.sbatch
elif [ "$1" == "C" ]; then
    sbatch --export=ALL,OUTNAME=${RUNNAME:-run6},SWEEP=0 scripts/job_final.sbatch
    sbatch --export=ALL,OUTNAME=${OOCTNAME:-ooct1},WAIT_BUILD=1 scripts/job_ooc_tools.sbatch
else
    sbatch scripts/job_final.sbatch
    sbatch --export=ALL,NSRC=1,OUTNAME=${OOCNAME:-ooc4},WAIT_BUILD=1 scripts/job_ooc.sbatch
fi
squeue -u "$USER"
