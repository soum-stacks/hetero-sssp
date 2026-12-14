#!/bin/bash
# Builds the drivers for the external out-of-core SSSP systems (sources fetched into
# third_party/ooc by scripts/fetch_ooc_tools.sh, see third_party/ooc/PATCHES.md):
#   bin/emogi_hsg   EMOGI  (VLDB'21)  - unmodified SSSP kernels, in-memory graph hand-over
#   bin/subway_hsg  Subway (EuroSys'20) - unmodified classes/kernels, in-memory graph hand-over
#   third_party/ooc/HyTGraph/build/hybrid_sssp  HyTGraph (ICDE'23) with a "-format hsg" loader
# Safe to re-run; each part that fails is reported and skipped by job_ooc_tools.
cd "$(dirname "$0")/.."
source scripts/env.sh >/dev/null 2>&1 || true
ROOT=$(pwd)
ok=0
for S in EMOGI Subway HyTGraph; do
    [ -d third_party/ooc/$S ] || echo "   third_party/ooc/$S missing: run scripts/fetch_ooc_tools.sh first (needs internet)"
done
echo "== building EMOGI / Subway drivers"
make ooc 2>&1 | tail -n 5 || true
[ -x bin/emogi_hsg ] && echo "   EMOGI driver ok" || { echo "   EMOGI driver FAILED"; ok=1; }
[ -x bin/subway_hsg ] && echo "   Subway driver ok" || { echo "   Subway driver FAILED"; ok=1; }
echo "== building HyTGraph"
[ -x "$HOME/.local/bin/cmake" ] && export PATH="$HOME/.local/bin:$PATH"
echo "   $(cmake --version 2>/dev/null | head -1)"
H=third_party/ooc/HyTGraph
if [ ! -x $H/build/hybrid_sssp ] || [ bin/libextgraph.a -nt $H/build/hybrid_sssp ]; then
    mkdir -p $H/build && cd $H/build
    cmake .. -DHSG_ROOT="$ROOT" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_DEFAULT_CMP0146=OLD -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > cmake.log 2>&1 || tail -n 20 cmake.log
    make hybrid_sssp -j "${SLURM_CPUS_PER_TASK:-8}" > make.log 2>&1 || { grep -n -E " error|Error|undefined" make.log | head -n 20; }
    cd "$ROOT"
fi
[ -x $H/build/hybrid_sssp ] && echo "   HyTGraph ok" || { echo "   HyTGraph FAILED (see $H/build/make.log)"; ok=1; }
exit $ok
