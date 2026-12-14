#!/bin/bash
# =============================================================================
# Common environment for all Hetero-SSSP scripts (source from the project root).
#
# Storage policy (the cluster has a small per-user quota on /scratch):
#   /scratch/.../hetero_sssp/data/raw/*.gz   compressed raw graphs (~1.4 GB, permanent)
#   /scratch/.../hetero_sssp/data/src/*.src  source lists (tiny)
#   <node-local disk>/hsssp_<user>_<job>/    per-job working dir: unpacked text +
#                                            binary graph caches (~10 GB), deleted
#                                            automatically when the job ends
# =============================================================================
export ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export DATA="$ROOT/data"
export RAW="$DATA/raw"
export SRCDIR="$DATA/src"
export RESULTS="$ROOT/results"
export LOGS="$ROOT/logs"
export TP="$ROOT/third_party"
export GUNROCK_TAG="${GUNROCK_TAG:-v2.0.0}"
export GUNROCK_DIR="$TP/gunrock"
export GUNROCK_BIN="$GUNROCK_DIR/build/bin/sssp"
export GUNROCK_HSG="$GUNROCK_DIR/build/bin/sssp_hsg"
export BIN="$ROOT/bin/hetero_sssp"
mkdir -p "$RAW" "$SRCDIR" "$RESULTS" "$LOGS" "$TP" 2>/dev/null

# --- CUDA toolchain -----------------------------------------------------------
if ! command -v nvcc >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then module load cuda >/dev/null 2>&1 || true; fi
    command -v nvcc >/dev/null 2>&1 || for d in /usr/local/cuda/bin /usr/local/cuda-12/bin /usr/local/cuda-11.8/bin; do
        [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
    done
fi
if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
[ -d "$TP/cmake/bin" ] && export PATH="$TP/cmake/bin:$PATH"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-16}}"
export OMP_PROC_BIND=false

# --- benchmark graphs: name|kind|url-or-spec|raw file name (stored as <file>.gz) ---
DIMACS_A="http://www.diag.uniroma1.it/challenge9/data/USA-road-d"
DIMACS_B="http://www.dis.uniroma1.it/challenge9/data/USA-road-d"
SNAP="https://snap.stanford.edu/data"
GRAPHS=(
  "roadNet-CA|snap|$SNAP/roadNet-CA.txt.gz|roadNet-CA.txt"
  "roadNet-TX|snap|$SNAP/roadNet-TX.txt.gz|roadNet-TX.txt"
  "USA-road-d.W|dimacs|USA-road-d.W.gr.gz|USA-road-d.W.gr"
  "USA-road-d.CTR|dimacs|USA-road-d.CTR.gr.gz|USA-road-d.CTR.gr"
  "USA-road-d.USA|dimacs|USA-road-d.USA.gr.gz|USA-road-d.USA.gr"
  "p2p-Gnutella31|snap|$SNAP/p2p-Gnutella31.txt.gz|p2p-Gnutella31.txt"
  "web-Google|snap|$SNAP/web-Google.txt.gz|web-Google.txt"
  "wiki-Talk|snap|$SNAP/wiki-Talk.txt.gz|wiki-Talk.txt"
  "soc-LiveJournal1|snap|$SNAP/soc-LiveJournal1.txt.gz|soc-LiveJournal1.txt"
  "com-orkut|snap|$SNAP/bigdata/communities/com-orkut.ungraph.txt.gz|com-orkut.txt"
  "rmat22_ef16|rmat|rmat:22:16|-"
  "rmat23_ef16|rmat|rmat:23:16|-"
)
# Restrict graphs:  ONLY="roadNet-CA web-Google" sbatch ...
graph_selected() { [ -z "${ONLY:-}" ] && return 0; for x in $ONLY; do [ "$x" == "$1" ] && return 0; done; return 1; }

# --- node-local working directory ---------------------------------------------
# Picks the writable local filesystem with the most free space (not /scratch,
# not /home), creates a per-job directory and removes it when the job exits.
pick_local() {
    local best="" bestfree=0 d free
    for d in "${LOCAL_BASE:-}" "${SLURM_TMPDIR:-}" "${TMPDIR:-}" /local /scratch_local /localscratch /data /tmp /var/tmp; do
        [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
        case "$(readlink -f "$d")" in /scratch*|/home*) continue;; esac
        free=$(df -Pk "$d" 2>/dev/null | awk 'NR==2{print $4}')
        [ -n "$free" ] && [ "$free" -gt "$bestfree" ] && { best="$d"; bestfree="$free"; }
    done
    [ -z "$best" ] && { echo "no writable node-local directory found" >&2; return 1; }
    export LOCAL="$best/hsssp_${USER}_${SLURM_JOB_ID:-$$}"
    export CACHE="$LOCAL/cache" LRAW="$LOCAL/raw"
    mkdir -p "$CACHE" "$LRAW" || return 1
    trap 'rm -rf "$LOCAL"' EXIT
    echo "[local] working dir $LOCAL ($((bestfree / 1048576)) GB free)"
}

# Make sure <name>.hsg exists in the node-local cache; prints its path.
stage_graph() {
    local name="$1" kind="$2" spec="$3" file="$4" h="$CACHE/$1.hsg"
    if [ ! -s "$h" ]; then
        if [ "$kind" == "rmat" ]; then
            "$BIN" --graph "$spec" --cache-dir "$CACHE" --no-run --sources 1 >&2
        else
            local txt
            if   [ -s "$RAW/$file.gz" ]; then txt="$LRAW/$file"; gzip -dc "$RAW/$file.gz" > "$txt" || { echo "[stage] cannot unpack $file.gz" >&2; return 1; }
            elif [ -s "$RAW/$file" ];    then txt="$RAW/$file"
            else echo "[stage] $name: $RAW/$file.gz missing" >&2; return 1; fi
            "$BIN" --graph "$txt" --cache-dir "$CACHE" --no-run --sources 1 >&2
            [ "$txt" != "$RAW/$file" ] && rm -f "$txt"
        fi
    fi
    [ -s "$h" ] && echo "$h"
}

ensure_bin() {
    if [ ! -x "$BIN" ] || [ -n "$(find "$ROOT/src" -newer "$BIN" \( -name '*.cu' -o -name '*.cuh' -o -name '*.hpp' -o -name '*.h' \) ! -name 'gunrock_hsg.cu' 2>/dev/null | head -1)" ]; then
        echo "[build] compiling hetero_sssp"
        make -C "$ROOT" clean >/dev/null 2>&1
        make -C "$ROOT" ARCH=sm_86 || { echo "BUILD FAILED"; return 1; }
    fi
}

print_env() {
    echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-none}"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    command -v nvcc >/dev/null && nvcc --version | tail -1
    echo "gcc: $(gcc -dumpversion)  OMP_NUM_THREADS=$OMP_NUM_THREADS"
    echo "scratch usage: $(du -sh "$ROOT" 2>/dev/null | cut -f1)"
}
