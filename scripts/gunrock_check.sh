#!/bin/bash
# Is the Gunrock number real? Runs Gunrock's UNMODIFIED example binary (bin/sssp,
# built from the official v2.0.0 source, reads Matrix Market) and our driver
# sssp_hsg (calls the same gunrock::sssp::run) on the same graph, weights and
# source, and checks the stock binary's own CPU validation.
# Writes results/$OUTNAME/gunrock_check.csv. Called by job_final; can also run alone:
#   OUTNAME=run2 sbatch --wrap "bash scripts/gunrock_check.sh" --partition=iss --gres=gpu:1 --time=00:30:00
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
[ -x "$GUNROCK_BIN" ] && [ -x "$GUNROCK_HSG" ] || { echo "[check] Gunrock binaries missing ($GUNROCK_BIN, $GUNROCK_HSG)"; exit 0; }
ensure_bin || exit 1
pick_local || exit 1
OUT="$RESULTS/${OUTNAME:-run2}"; mkdir -p "$OUT"
CK="$OUT/gunrock_check.csv"; LOGF="$OUT/gunrock_check_log.txt"
echo "graph,src,stock_ms,driver_ms,stock_errors" > "$CK"; : > "$LOGF"
declare -A ENTRY; for e in "${GRAPHS[@]}"; do ENTRY[${e%%|*}]="$e"; done
for name in ${CHECK_GRAPHS:-roadNet-CA web-Google wiki-Talk}; do
    IFS='|' read -r n k s f <<< "${ENTRY[$name]}"
    G=$(stage_graph "$n" "$k" "$s" "$f") || continue
    M="$LOCAL/$name.mtx"
    "$BIN" --graph "$G" --export-mtx "$M" --no-run --sources 1 >> "$LOGF" 2>&1
    if [ -s "$SRCDIR/$name.src" ]; then SRCS=$(head -n 2 "$SRCDIR/$name.src"); else SRCS=$("$BIN" --graph "$G" --no-run --sources 2 | awk '/^Sources:/{print $2, $3}'); fi
    for s in $SRCS; do
        echo "==== $name src=$s : stock Gunrock sssp" >> "$LOGF"
        so=$("$GUNROCK_BIN" -m "$M" -s "$s,$s,$s,$s" -n 4 --validate 2>&1); echo "$so" | grep -v "^ *[0-9.e+-]* *$" | tail -n 8 >> "$LOGF"
        st=$(echo "$so" | awk -F': ' '/GPU Elapsed Time/{split($2,a," "); print a[1]}')
        er=$(echo "$so" | awk -F': ' '/Number of errors/{print $2}')
        echo "$s" > "$LOCAL/one.src"
        dr=$("$GUNROCK_HSG" --graph "$G" --sources-in "$LOCAL/one.src" --sources 1 --runs 3 --warmup 1 2>&1 | tee -a "$LOGF" | awk '$1=="Gunrock" && $2 ~ /^src=/{print $3}')
        echo "$name,$s,${st:-fail},${dr:-fail},${er:-?}" | tee -a "$CK"
    done
    rm -f "$M" "$G"
done
