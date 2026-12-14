#!/bin/bash
#SBATCH --job-name=hsssp_ooc
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ooc_%j.out
#SBATCH --error=logs/ooc_%j.err
# -----------------------------------------------------------------------------
# Graphs larger than GPU memory (R-MAT, symmetric, edge factor 16):
#   scale 25 (~1.07B directed edges,  8.6 GB)   fits in VRAM
#   scale 26 (~2.1B,  ~17 GB)                   fits only without Gunrock-style COO staging
#   scale 27 (~4.2B,  ~34 GB)                   1.4x the A5000 memory
# Memory strategies compared with the SAME Hetero-SSSP algorithm:
#   device   : everything in VRAM (OOM when it does not fit)
#   hybrid   : ours - hot prefix of the adjacency in VRAM, rest in pinned host
#              memory read over PCIe (zero-copy), warp-coalesced
#   zerocopy : all adjacency in pinned host memory (EMOGI-style, VLDB'21)
#   uvm      : CUDA Unified Memory with oversubscription (ReadMostly advice)
# plus the GPU-BF baseline under zerocopy/uvm (classic out-of-core approach).
# -----------------------------------------------------------------------------
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
print_env; free -g
if [ "${WAIT_BUILD:-0}" == "1" ]; then     # submitted together with job_final: let it build first
    SRCSUM=$(cat src/*.cu src/*.cuh src/*.hpp src/*.h | md5sum | cut -c1-32)
    for i in $(seq 1 60); do [ "$(cat data/.build_ok 2>/dev/null)" == "$SRCSUM" ] && break; sleep 30; done
fi
ensure_bin || exit 1
OUT="$RESULTS/${OUTNAME:-ooc_${SLURM_JOB_ID:-local}}"; mkdir -p "$OUT"
SCALES=${SCALES:-"25 26 27"}; RUNS=${RUNS:-3}; NSRC=${NSRC:-2}
for S in $SCALES; do
    echo "================ R-MAT scale $S: Hetero-SSSP x {device,hybrid,zerocopy,uvm}  ($(date +%T))"
    timeout 5400 "$BIN" --graph rmat:$S:16 --mem device,hybrid,zerocopy,uvm --methods hetero --sources "$NSRC" \
        --runs "$RUNS" --warmup 1 --csv "$OUT/ooc.csv" --tag ooc 2>&1 | tee "$OUT/log_rmat${S}_hetero.txt"
    echo "================ R-MAT scale $S: GPU-BF x {device,zerocopy,uvm}  ($(date +%T))"
    timeout 5400 "$BIN" --graph rmat:$S:16 --mem device,zerocopy,uvm --methods bf --sources "$NSRC" \
        --runs "$RUNS" --warmup 1 --csv "$OUT/ooc.csv" --tag ooc 2>&1 | tee "$OUT/log_rmat${S}_bf.txt"
done
python3 scripts/summarize.py "$OUT" || true
