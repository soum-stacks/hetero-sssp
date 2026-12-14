// =============================================================================
// Loader helpers shared by hetero_sssp (--wscale) and the external-system drivers
// (EMOGI, Subway, HyTGraph). Each driver feeds the SAME in-memory graph that
// hetero_sssp uses (same generator/loader, same weights, same sources) to the
// external system, instead of writing a multi-GB file first (the scratch quota
// is 5.7 GB; rmat27 alone is 34 GB). The external algorithms run unmodified.
//
// Integer weights: Subway and HyTGraph only support unsigned-integer weights,
// so the out-of-core study quantises every weight to round(w * WSCALE)
// (default 1000 -> integers 100..999) for ALL systems, ours included.
// =============================================================================
#pragma once
#include "graph.hpp"
#include <omp.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>

inline std::vector<std::string> ooc_split(const std::string& s, char c) {
    std::vector<std::string> r; std::string cur;
    for (char ch : s) { if (ch == c) { r.push_back(cur); cur.clear(); } else cur += ch; }
    r.push_back(cur); return r;
}

// Load "rmat:S:EF[:sym|dir]", a .hsg cache, a SNAP .txt or a DIMACS .gr file.
inline bool ooc_load_graph(const std::string& spec, HostGraph& g, std::string& gname, uint64_t seed,
                           bool pinned, const std::string& cache_dir = "") {
    if (spec.rfind("rmat:", 0) == 0) {
        auto f = ooc_split(spec, ':');
        int sc = atoi(f[1].c_str()), ef = f.size() > 2 ? atoi(f[2].c_str()) : 16;
        bool sym = !(f.size() > 3 && f[3] == "dir");
        gname = "rmat" + std::to_string(sc) + "_ef" + std::to_string(ef) + (sym ? "" : "_dir");
        std::string cp = cache_dir.empty() ? "" : cache_dir + "/" + gname + ".hsg";
        if (!cp.empty() && file_exists(cp) && load_hsg(g, cp, pinned)) return true;
        build_rmat(g, sc, ef, sym, seed, pinned);
        return g.n > 0;
    }
    gname = base_name(spec);
    if (ends_with(spec, ".hsg")) return load_hsg(g, spec, pinned);
    std::string cp = cache_dir.empty() ? "" : cache_dir + "/" + gname + ".hsg";
    if (!cp.empty() && file_exists(cp) && load_hsg(g, cp, pinned)) return true;
    return ends_with(spec, ".gr") ? load_dimacs(g, spec, seed, false, pinned) : load_snap(g, spec, seed, pinned);
}

// w -> round(w * scale), clamped to >= 1. Monotone, so weight-sorted lists stay sorted.
inline void quantize_weights(HostGraph& g, float scale) {
    if (scale <= 0) return;
#pragma omp parallel for schedule(static)
    for (int64_t e = 0; e < g.m; ++e) g.adj[e].w = std::max(1.0f, std::nearbyint(g.adj[e].w * scale));
}

inline std::vector<vid_t> ooc_sources(const HostGraph& g, const std::string& srcin, int nsrc, uint64_t seed) {
    std::vector<vid_t> s;
    if (!srcin.empty()) { FILE* f = fopen(srcin.c_str(), "r"); int x; while (f && fscanf(f, "%d", &x) == 1) s.push_back(x); if (f) fclose(f); }
    if (s.empty()) s = pick_sources(g, nsrc, seed);
    if ((int)s.size() > nsrc) s.resize(nsrc);
    return s;
}
