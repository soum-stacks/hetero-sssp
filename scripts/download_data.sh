#!/bin/bash
# =============================================================================
# Keep every raw graph as data/raw/<file>.gz (compressed, small quota footprint).
#  * plain-text files already in data/raw are compressed in place (smallest
#    first, so each step frees space for the next one)
#  * .gz files with their original download names are renamed
#  * anything still missing is downloaded (needs internet -> login node)
# Jobs unpack the graphs onto the compute node's local disk (see env.sh).
# =============================================================================
set -u
source "$(dirname "$0")/env.sh"
cd "$RAW" || exit 1
# 1) compress plain text, smallest first
for f in $(ls -S -r 2>/dev/null); do
    case "$f" in *.gz|*.part|*.tmp) continue;; esac
    [ -f "$f" ] || continue
    echo "[compress] $f ($(du -h "$f" | cut -f1))"
    gzip -1 -f "$f" || { echo "[compress] FAILED on $f (quota?)"; rm -f "$f.gz"; }
done
# 2) normalise names / download missing
fetch() {   # fetch <out.gz> <url1> [url2]
    local out="$1"; shift
    for u in "$@"; do
        echo "[download] $u"
        if wget -q --tries=3 -O "$out.part" "$u" || curl -fsSL --retry 3 -o "$out.part" "$u"; then mv "$out.part" "$out"; return 0; fi
        rm -f "$out.part"
    done
    echo "[download] FAILED: $out"; return 1
}
for e in "${GRAPHS[@]}"; do
    IFS='|' read -r name kind url file <<< "$e"
    graph_selected "$name" || continue
    [ "$kind" == "rmat" ] && continue
    [ -s "$file.gz" ] && { echo "[ok] $file.gz"; continue; }
    alt="$(basename "$url")"
    [ -s "$alt" ] && [ "$alt" != "$file.gz" ] && { mv "$alt" "$file.gz"; echo "[ok] $alt -> $file.gz"; continue; }
    if [ "$kind" == "dimacs" ]; then fetch "$file.gz" "$DIMACS_A/$url" "$DIMACS_B/$url"
    else fetch "$file.gz" "$url"; fi
done
ls -lh "$RAW"
