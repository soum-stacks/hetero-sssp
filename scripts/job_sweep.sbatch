#!/bin/bash
#SBATCH --job-name=hsssp_sweep
#SBATCH --partition=iss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
# Parameter sensitivity (proposal Sec. 4.3 item 5) and data for tuning the probe's defaults.
# Every Hetero time includes the probe. Tags:
#  road  : dk<K> initial Delta = K*w_mean/avg_deg (adaptive and fixed), redhi<R> redundancy ceiling
#          (adaptive, with and without deferral), parlo<P> parallelism floor, bpsm<B> persistent blocks/SM
#  social: d<D> initial Delta (adaptive and fixed), redhi<R>, parlo<P>, wide4k/wide64k executor
#          thresholds, blockt<T>/warpt<T>/huget<T> tier thresholds, bpsm<B>
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh; print_env
ensure_bin || exit 1
pick_local || exit 1
OUT="$RESULTS/${OUTNAME:-sweep_${SLURM_JOB_ID:-local}}"; mkdir -p "$OUT"
R=(--runs 3 --warmup 1 --csv "$OUT/sweep.csv")
declare -A ENTRY; for e in "${GRAPHS[@]}"; do ENTRY[${e%%|*}]="$e"; done
stage() { IFS='|' read -r n k s f <<< "${ENTRY[$1]}"; stage_graph "$n" "$k" "$s" "$f"; }
srcs()  { if [ -s "$SRCDIR/$1.src" ]; then echo "--sources-in $SRCDIR/$1.src"; else echo "--sources 2"; fi; }
run() { local G=$1 name=$2 tag=$3; shift 3
        "$BIN" --graph "$G" "${R[@]}" $(srcs "$name") --tag "$tag" "$@" 2>&1 | grep -E "Hetero|FAIL|WRONG|==="; }
for name in ${ROAD_GRAPHS:-roadNet-CA USA-road-d.USA}; do
    echo "################ $name ($(date +%T))"
    G=$(stage $name) || continue
    run "$G" $name base --methods hetero,hetero-defer,hetero-notier,hetero-nowide,hetero-nopersist,hetero-leaf
    for K in 2 4 8 16 32 64; do run "$G" $name "dk$K" --methods hetero,hetero-fixed --delta-k $K; done
    for RH in 1.5 2.0 4.0 6.0; do run "$G" $name "redhi$RH" --methods hetero,hetero-defer --red-hi $RH; done
    for P in 1024 4096 8192; do run "$G" $name "parlo$P" --methods hetero --par-lo $P; done
    for B in 1 4; do run "$G" $name "bpsm$B" --methods hetero --persist-bpsm $B; done
    rm -f "$G"
done
for name in ${SOCIAL_GRAPHS:-web-Google wiki-Talk soc-LiveJournal1 com-orkut rmat23_ef16}; do
    echo "################ $name ($(date +%T))"
    G=$(stage $name) || continue
    run "$G" $name base --methods hetero,hetero-noleaf,hetero-leaf,hetero-nodefer,hetero-nopersist,hetero-nowide,hetero-p
    for HT in 4096 8192 131072; do run "$G" $name "huget$HT" --methods hetero --huge-t $HT; done
    for D in 0.1 0.2 0.3 0.4 0.6 0.8; do run "$G" $name "d$D" --methods hetero,hetero-fixed --delta0 $D; done
    for RH in 1.2 2.0; do run "$G" $name "redhi$RH" --methods hetero --red-hi $RH; done
    for P in 4096 131072; do run "$G" $name "parlo$P" --methods hetero --par-lo $P; done
    run "$G" $name wide4k  --methods hetero --wide-on 4096  --wide-off 1024
    run "$G" $name wide64k --methods hetero --wide-on 65536 --wide-off 16384
    for BT in 256 1024 2048; do run "$G" $name "blockt$BT" --methods hetero --block-t $BT; done
    for WT in 16 64; do run "$G" $name "warpt$WT" --methods hetero --warp-t $WT; done
    for B in 1 4; do run "$G" $name "bpsm$B" --methods hetero --persist-bpsm $B; done
    rm -f "$G"
done
python3 scripts/summarize.py "$OUT" > /dev/null 2>&1 || true
echo "sweep results in $OUT  ($(date))"
