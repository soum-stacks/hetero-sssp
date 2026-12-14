#!/bin/bash
# =============================================================================
# Install Gunrock (essentials) SSSP for the A5000 (sm_86).
#   * OFFLINE: if third_party/gunrock_offline_bundle.tar.gz is present (source +
#     all dependencies + portable CMake 3.27), no internet is needed at all.
#   * otherwise needs internet for 'git clone' + CMake FetchContent (thrust/cub,
#     moderngpu, cxxopts, nlohmann-json, cmake-modules) -> run once on the
#     LOGIN node:      bash scripts/setup_gunrock.sh
#   * compiling only needs nvcc; if the login node cannot compile, the job
#     scripts finish the build on the compute node (deps are already fetched).
#   * Gunrock v2.0.0 (Nov 2023) = last NVIDIA-only release whose sssp example
#     runs the classic SSSP (v2.1.0 defaults to DAWN, main/v2.2 adds HIP).
# =============================================================================
set -u
source "$(dirname "$0")/env.sh"
CONFIGURE_ONLY=0; [ "${1:-}" == "--configure-only" ] && CONFIGURE_ONLY=1

ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" == "$2" ]; }

# ---- offline bundle (no internet needed): third_party/gunrock_offline_bundle.tar.gz
#      = Gunrock v2.0.0 source + all fetched dependencies + portable CMake 3.27
BUNDLE="$TP/gunrock_offline_bundle.tar.gz"
if [ -f "$BUNDLE" ] && { [ ! -f "$GUNROCK_DIR/CMakeLists.txt" ] || [ ! -x "$TP/cmake/bin/cmake" ]; }; then
    echo "[gunrock] extracting offline bundle $BUNDLE"
    tar -xzf "$BUNDLE" -C "$TP" || { echo "[gunrock] bundle extraction failed"; exit 1; }
fi
[ -x "$TP/cmake/bin/cmake" ] && export PATH="$TP/cmake/bin:$PATH"

# ---- cmake >= 3.24 -----------------------------------------------------------
CM="$(command -v cmake || true)"; CMV="$( [ -n "$CM" ] && cmake --version | head -1 | awk '{print $3}' || echo 0)"
if ! ver_ge "$CMV" "3.24"; then
    echo "[gunrock] cmake $CMV too old -> installing a recent cmake"
    if python3 -m pip install --user --quiet "cmake>=3.24,<3.30" 2>/dev/null && [ -x "$HOME/.local/bin/cmake" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        V=3.27.9
        wget -q -O "$TP/cmake.tgz" "https://github.com/Kitware/CMake/releases/download/v$V/cmake-$V-linux-x86_64.tar.gz" \
            || curl -sL -o "$TP/cmake.tgz" "https://github.com/Kitware/CMake/releases/download/v$V/cmake-$V-linux-x86_64.tar.gz"
        tar -xzf "$TP/cmake.tgz" -C "$TP" && rm -rf "$TP/cmake" && mv "$TP/cmake-$V-linux-x86_64" "$TP/cmake" && rm -f "$TP/cmake.tgz"
        export PATH="$TP/cmake/bin:$PATH"
    fi
fi
echo "[gunrock] using $(cmake --version | head -1)"

# ---- clone -------------------------------------------------------------------
if [ ! -f "$GUNROCK_DIR/CMakeLists.txt" ]; then
    git clone --depth 1 --branch "$GUNROCK_TAG" https://github.com/gunrock/gunrock.git "$GUNROCK_DIR" || { echo "[gunrock] clone failed"; exit 1; }
fi

# ---- configure (fetches dependencies) ---------------------------------------
if ! command -v nvcc >/dev/null 2>&1; then echo "[gunrock] nvcc not found (load the CUDA module)"; exit 1; fi
HOSTCXX="${HOSTCXX:-$(command -v g++)}"
cd "$GUNROCK_DIR"
# ---- register our driver (examples/algorithms/sssp_hsg): Gunrock's SSSP reading our .hsg graphs
mkdir -p examples/algorithms/sssp_hsg
cat > examples/algorithms/sssp_hsg/CMakeLists.txt <<'CMK'
set(APPLICATION_NAME sssp_hsg)
add_executable(${APPLICATION_NAME})
target_sources(${APPLICATION_NAME} PRIVATE ${HSSSP_ROOT}/src/gunrock_hsg.cu)
target_include_directories(${APPLICATION_NAME} PRIVATE ${HSSSP_ROOT}/src)
target_link_libraries(${APPLICATION_NAME} PRIVATE essentials)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(${APPLICATION_NAME} PRIVATE OpenMP::OpenMP_CXX)
  target_compile_options(${APPLICATION_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
endif()
get_target_property(ESSENTIALS_ARCHITECTURES essentials CUDA_ARCHITECTURES)
set_target_properties(${APPLICATION_NAME} PROPERTIES CUDA_ARCHITECTURES ${ESSENTIALS_ARCHITECTURES})
message(STATUS "Example Added: ${APPLICATION_NAME}")
CMK
grep -q "add_subdirectory(sssp_hsg)" examples/algorithms/CMakeLists.txt || \
    sed -i 's|^add_subdirectory(sssp)$|add_subdirectory(sssp)\nadd_subdirectory(sssp_hsg)|' examples/algorithms/CMakeLists.txt
# (re)configure every time: cheap, and picks up flag changes in an existing build dir.
# -lstdc++fs: Gunrock uses std::filesystem, which gcc 8 keeps in a separate library.
EXTRA=""; [ -d "$GUNROCK_DIR/externals/thrust-src" ] && EXTRA="-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DESSENTIALS_BUILD_TESTS=OFF -DESSENTIALS_BUILD_BENCHMARKS=OFF \
      -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" -DHSSSP_ROOT="$ROOT" \
      -DCMAKE_CXX_STANDARD_LIBRARIES="-lstdc++fs" -DCMAKE_CUDA_STANDARD_LIBRARIES="-lstdc++fs" \
      $EXTRA > build_configure.log 2>&1 || { echo "[gunrock] cmake configure failed:"; tail -n 30 build_configure.log; exit 1; }
[ $CONFIGURE_ONLY == 1 ] && { echo "[gunrock] configured (build later)"; exit 0; }

# ---- build only the sssp example ----------------------------------------------
cmake --build build --target sssp_hsg sssp -j "${OMP_NUM_THREADS:-8}" > build_sssp.log 2>&1
if [ ! -x "$GUNROCK_DIR/build/bin/sssp_hsg" ] || [ ! -x "$GUNROCK_BIN" ]; then echo "[gunrock] build failed, last lines of $GUNROCK_DIR/build_sssp.log:"; grep -iE "error|undefined" build_sssp.log | head -n 20; tail -n 15 build_sssp.log; exit 1; fi
echo "[gunrock] OK: $GUNROCK_DIR/build/bin/sssp_hsg (+ $GUNROCK_BIN)"
