#!/bin/bash
# Fetches the three external out-of-core SSSP systems used in the comparison, at the exact
# upstream commits we tested, and applies our small patches (see third_party/ooc/PATCHES.md).
#
#   EMOGI    (VLDB'21)    https://github.com/illinois-impact/EMOGI   382dbcce
#   Subway   (EuroSys'20) https://github.com/AutomataLab/Subway      a0ef2d1a
#   HyTGraph (ICDE'23)    https://github.com/iDC-NEU/HyTGraph        3e5b0e47
#
# Their sources are not stored in this repository; they stay under their own licences.
# Needs internet access: run it on a login node or a laptop, not on a compute node, then
# build with scripts/setup_ooc_tools.sh. Safe to re-run (an existing copy is left as it is).
set -euo pipefail
cd "$(dirname "$0")/.."
OOC=third_party/ooc

fetch() {   # name url commit
    local name=$1 url=$2 commit=$3
    if [ -d "$OOC/$name" ]; then echo "== $name: $OOC/$name exists, skipped"; return 0; fi
    echo "== $name: cloning $url at $commit"
    git clone -q "$url" "$OOC/$name"
    git -C "$OOC/$name" checkout -q "$commit"
    rm -rf "$OOC/$name/.git"
    if [ "$name" = HyTGraph ]; then
        rm -rf "$OOC/$name/deps/cub"    # we build against the CUB that ships with CUDA
    fi
    (cd "$OOC/$name" && patch -s -p1 < "../patches/$name.patch")
    echo "   patched with $OOC/patches/$name.patch"
}

fetch EMOGI    https://github.com/illinois-impact/EMOGI.git 382dbcce08bcd6e39c0cb31e1a894e5d5954dc01
fetch Subway   https://github.com/AutomataLab/Subway.git    a0ef2d1a1a6253a044ce3a980a5eaab737c7b24a
fetch HyTGraph https://github.com/iDC-NEU/HyTGraph.git      3e5b0e47035972cd8ba1e0a9c89d99c108041de9
echo "done: now run  bash scripts/setup_ooc_tools.sh  (on a GPU node, or inside job_ooc_tools.sbatch)"
