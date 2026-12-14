#!/bin/bash
#SBATCH --job-name=hsssp_ooct
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ooct_%j.out
#SBATCH --error=logs/ooct_%j.err
# -----------------------------------------------------------------------------
# Hetero-SSSP vs state-of-the-art out-of-GPU-memory graph systems, on the SAME
# R-MAT graphs, the same weights and the same source:
#   EMOGI    (Min et al., VLDB 2021)        zero-copy, its own SSSP kernels
#   Subway   (Sabet et al., EuroSys 2020)   active-subgraph transfer, sssp-async
#   HyTGraph (Wang et al., ICDE 2023)       hybrid zero-copy / explicit transfer
# Subway and HyTGraph only take integer weights, so every system (ours too) runs
# with weights quantised to round(w * 1000). Every result is checked with the
# same optimality certificate. Each system is timed with its own timer.
#   rmat25 (1.05B edges) and rmat26 (2.10B) fit in 24 GB; rmat27 (4.22B, 34 GB) does not, so it runs first.
#   Rows are appended to ooc_tools.csv as each system finishes, so a job cut off at 2 h keeps what it has.
# -----------------------------------------------------------------------------
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs results
source scripts/env.sh
print_env; free -g
if [ "${WAIT_BUILD:-0}" == "1" ]; then     # submitted together with job_final: let it build hetero_sssp first
    SRCSUM=$(cat src/*.cu src/*.cuh src/*.hpp src/*.h | md5sum | cut -c1-32)
    for i in $(seq 1 60); do [ "$(cat data/.build_ok 2>/dev/null)" == "$SRCSUM" ] && break; sleep 30; done
fi
ensure_bin || exit 1
bash scripts/setup_ooc_tools.sh
OUT="$RESULTS/${OUTNAME:-ooct3}"; mkdir -p "$OUT"
CSV="$OUT/ooc_tools.csv"
SCALES=${SCALES:-"27 25 26"}; RUNS=${RUNS:-3}; WS=${WSCALE:-1000}; TMO=${TOOL_TIMEOUT:-1200}
HYT=third_party/ooc/HyTGraph/build/hybrid_sssp
for S in $SCALES; do
    G="rmat:$S:16"
    # graphs that fit: all-in-GPU and hybrid (which then keeps everything on the GPU);
    # rmat27: hybrid (degree-aware, ours) + design ablations: id-prefix placement, all lists
    # in host memory (zero-copy, as EMOGI) x host lists always split light/heavy
    # (Hetero-hostSplit) / always read whole (Hetero-hostWhole); ours: whole below 512 edges
    MEMS="hybrid,hybrid-prefix,zerocopy"; METH="hetero,hetero-hostdefer,hetero-hostfull"
    [ "$S" -le 26 ] && { MEMS="device,hybrid"; METH="hetero"; }
    echo "================ rmat$S  Hetero-SSSP ($MEMS)  ($(date +%T))"
    timeout $TMO "$BIN" --graph $G --wscale $WS --mem $MEMS --methods $METH --sources 1 --runs $RUNS --warmup 1 \
        --csv "$CSV" --tag ooct 2>&1 | tee "$OUT/log_rmat${S}_hetero.txt" | grep -E "===|Hetero|WRONG|weights|hybrid\]"
    SRC=$(awk -F, -v g="rmat${S}_ef16" '$1=="ooct" && $2==g && $6=="Hetero-SSSP" && $10!="" {print $8; exit}' "$CSV")
    [ -z "$SRC" ] && SRC=$("$BIN" --graph $G --no-run --sources 1 2>/dev/null | awk '/^Sources:/{print $2}')
    echo "source: $SRC"
    echo "$SRC" > "$OUT/src_rmat$S.txt"
    if [ -x bin/emogi_hsg ]; then
        echo "================ rmat$S  EMOGI  ($(date +%T))"
        timeout $TMO bin/emogi_hsg --graph $G --mem 2 --type 2 --sources-in "$OUT/src_rmat$S.txt" --sources 1 \
            --runs $RUNS --warmup 1 --wscale $WS --csv "$CSV" --tag ooct 2>&1 | tee "$OUT/log_rmat${S}_emogi.txt" | grep -vE "^\s*$" | tail -n 8
        if [ "$S" == "25" ]; then      # EMOGI variants (diagnostic, separate tag): other kernel, all in GPU memory, float weights
            for V in "bin/emogi_hsg --mem 2 --type 1" "bin/emogi_hsg --mem 0 --type 2" "bin/emogi_hsg_f --mem 2 --type 2" "bin/emogi_hsg_f --mem 0 --type 2"; do
                echo "---- $V"
                [ -x ${V%% *} ] && timeout $TMO $V --graph $G --sources-in "$OUT/src_rmat$S.txt" --sources 1 --runs 2 --warmup 1 \
                    --wscale $WS --csv "$CSV" --tag ooctdiag 2>&1 | tee -a "$OUT/log_rmat${S}_emogi_variants.txt" | grep -E "certif|median"
            done
        fi
    fi
    if [ -x bin/subway_hsg ]; then
        echo "================ rmat$S  Subway  ($(date +%T))"
        timeout $TMO bin/subway_hsg --graph $G --sources-in "$OUT/src_rmat$S.txt" --sources 1 \
            --runs $RUNS --warmup 1 --wscale $WS --csv "$CSV" --tag ooct 2>&1 | tee "$OUT/log_rmat${S}_subway.txt" | grep -vE "^\s*$" | tail -n 8
    fi
    if [ -x "$HYT" ]; then
        echo "================ rmat$S  HyTGraph  ($(date +%T))"
        python3 scripts/hyt_run.py "$HYT" $G "$SRC" "$CSV" --runs ${HYT_RUNS:-2} --wscale $WS --timeout ${HYT_TIMEOUT:-600} --tag ooct \
            2>&1 | tee "$OUT/log_rmat${S}_hytgraph.txt" | tail -n 12
    fi
done
python3 scripts/summarize.py "$OUT" || true
echo "######## DONE $(date)"
