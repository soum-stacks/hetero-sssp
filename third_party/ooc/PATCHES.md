# External out-of-core SSSP systems: sources and patches

Their sources are **not stored in this repository**; they stay under their own licences
(EMOGI ships no licence file; Subway is MIT; HyTGraph is Apache-2.0). This folder holds only our
patches. To get the exact trees we ran, fetch the pinned commits and apply the patches with

```bash
bash scripts/fetch_ooc_tools.sh     # needs internet: run it on a login node or a laptop
bash scripts/setup_ooc_tools.sh     # builds the three drivers (needs CUDA)
```

Cluster compute nodes usually have no internet access, so run the fetch step before submitting
`scripts/job_ooc_tools.sbatch`. The patches are in `patches/EMOGI.patch`, `patches/Subway.patch`
and `patches/HyTGraph.patch` (for HyTGraph the bundled `deps/cub` is also deleted, see below).

Each one runs its **own unmodified SSSP algorithm and kernels**. The only changes are listed below.
They are limited to:

- building with the cluster toolchain (gcc 8.5, CUDA 11.8, A5000 = sm_86);
- two real bugs in Subway that break it at the rmat27 scale;
- handing each system our in-memory graph and checking its answer.

| System | Paper | Upstream | Commit | Driver here |
|---|---|---|---|---|
| EMOGI | Min et al., "EMOGI: Efficient Memory-access for Out-of-memory Graph-traversal in GPUs", VLDB 2021 | github.com/illinois-impact/EMOGI | 382dbcce | `src/emogi_hsg.cu` → `bin/emogi_hsg` |
| Subway | Sabet et al., "Subway: Minimizing Data Transfer during Out-of-GPU-Memory Graph Processing", EuroSys 2020 | github.com/AutomataLab/Subway | a0ef2d1a | `src/subway_hsg.cu` → `bin/subway_hsg` |
| HyTGraph | Wang et al., "HyTGraph: GPU-Accelerated Graph Processing with Hybrid Transfer Management", ICDE 2023 | github.com/iDC-NEU/HyTGraph | 3e5b0e47 | `HyTGraph/build/hybrid_sssp -format hsg` |

## Common setup (all systems, ours included)

- **Same graph.** The graph is R-MAT, symmetric, edge factor 16, scales 25/26/27, generated in
  memory by `src/ooc_common.hpp` with the same seed for every system. No graph files are written
  because of the scratch quota.
- **Same weights.** Subway and HyTGraph accept only integer weights, so every system uses
  `w_int = max(1, round(w * 1000))`. Our weights in [0.1, 1] become integers in [100, 1000].
  Hetero-SSSP is run with `--wscale 1000`, so it solves exactly the same instance.
- **Same source.** It is taken from the Hetero-SSSP row of the CSV and passed to each tool.
- **Same check.** Every result goes through the same parallel optimality certificate
  (`ext_certify` in `src/ext_api.hpp`). The certificate checks that `d[src] = 0`, that no edge
  can be relaxed, and that every reached vertex other than the source has a tight in-edge.
- **Own timers.** Each system's own reported time is used. Graph loading, format conversion and
  host-to-device set-up are excluded for every system, as each system's own timer does.
  Hetero-SSSP's time includes its probe.

## EMOGI: `sssp.cu` unmodified (main comparison); one fix in the float variant

- **Main comparison:** `bin/emogi_hsg` compiles EMOGI's `sssp.cu` as-is. This is the SSSP for
  EMOGI's own input format (4-byte `.bel.val` weights): 8-byte edge ids, uint32 weights and native
  `atomicMin`. All weights here are integers (round(w·1000)), so this is EMOGI's natural version.
  - Its `main` is renamed with `#define main emogi_original_main`.
  - Our driver builds EMOGI's arrays (`uint64_t` edge ids, weight array) in managed memory for
    modes 1/2 and in device memory for mode 0, exactly as its `main` does.
  - It reproduces EMOGI's run loop, initialisation (`cudaMemset(cost, 0xFF)`) and cudaEvent
    timing, including the UVM_READONLY flush.
  - Mode used: `--mem 2` (UVM_DIRECT, EMOGI's zero-copy mode) with `--type 2` (COALESCE_CHUNK,
    its best kernel).
- **Float variant** (`bin/emogi_hsg_f`, `-DEMOGI_FLOAT`, `sssp_float.cu`) is diagnostic only.
  - Bug fix in its `AtomicMin(float*, float)`: the CAS stored `__int_as_float(value)`. That
    truncates the distance to an `int`, reinterprets the bits as a tiny denormal and converts it
    back to `uint32`, so a lowered distance became 0. Fixed to `__float_as_uint(value)`.
  - ooct1 used this file unfixed: every result failed the certificate, with almost no tight
    in-edges.
  - ooct2 used it fixed: it still missed 479–1,666 reachable vertices per graph (about 0.003%),
    so ooct3 switches to `sssp.cu` and adds a diagnostic of EMOGI's kernels and memory modes on
    rmat25 (results/ooct3, "EMOGI variants").

## Subway: two bug fixes, everything else unmodified

The Subway classes and kernels (`Graph`, `Subgraph`, `SubgraphGenerator`, `sssp_async` kernels)
are used as-is, following the `sssp-async` main loop. Its own timer region is used. The time to
build the first subgraph is reported separately in the CSV note.

1. `shared/subgraph.cu`, `max_partition_size`:
   - The original computes `8*4*num_nodes` in 32-bit `int`, which wraps to 0 at 2^27 vertices
     (rmat27). The resulting partition size is then larger than GPU memory.
   - Fix: `0.9 * (dev.totalGlobalMem - 8ULL*4*num_nodes) / sizeof(E)`.
2. `shared/subgraph_generator.cu`, `chunkSize`:
   - The original `ceil(numActiveNodes/numThreads)` is integer division inside `ceil`, so the
     last `numActiveNodes % numThreads` active vertices were never put in the subgraph.
   - Fix: `(numActiveNodes + numThreads - 1) / numThreads`.

## HyTGraph: build fixes and an in-memory loader

- `CMakeLists.txt`:
  - builds only `sm_86`;
  - uses the CUDA toolkit's CUB instead of the bundled `deps/cub`, which clashes with the
    toolkit's Thrust (the bundled copy is removed);
  - finds `libnvToolsExt` and `libcuda` through CMake instead of hard-coded paths;
  - an optional `HSG_ROOT` block links our `libextgraph.a` and defines `HSG_EXT`.
- `src/utils/utils.cpp`, under `#ifdef HSG_EXT`:
  - a missing `CreateGraph` declaration is added (a compile error with gcc 8+);
  - a `-format hsg` loader fills HyTGraph's own `graph_t` from our in-memory graph. Environment
    variables `HSG_WSCALE` and `HSG_SEED` are used;
  - `HsgCertify()` runs the certificate on the final distances.
- `samples/hybrid_sssp/hybrid_sssp.cu`: after HyTGraph's own `GatherValue`, it calls
  `HsgCertify` and prints `HSG_CERT OK|WRONG`.
- Timing: HyTGraph's own `Total time` (ms) is used. This is the convergence loop, with loading
  and InitGraph excluded, as HyTGraph reports it.
- Its engine, the hybrid zero-copy/explicit-transfer policy and the SSSP kernels are unmodified.
  HyTGraph stops at 1000 rounds; a run that reaches this limit shows up as `HSG_CERT WRONG`.
