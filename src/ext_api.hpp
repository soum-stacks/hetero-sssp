// =============================================================================
// Plain C++11 interface between hetero_sssp's graph loader and the drivers for
// external out-of-core SSSP systems (EMOGI, Subway, HyTGraph). Kept free of
// hetero_sssp's own type names so it can sit next to the external code bases
// (Subway, for instance, defines its own global `Edge`).
//
// ext_load() builds or loads exactly the graph hetero_sssp uses (same generator,
// seed, weights and sources), optionally quantises every weight to
// round(w * wscale) (Subway and HyTGraph only accept integer weights), and
// hands out its CSR. The caller converts it to the external layout and then
// calls ext_release() to free our copy before the external system allocates.
// =============================================================================
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <vector>
#include <omp.h>

struct ExtEdge { int32_t v; float w; };           // same layout as hetero_sssp's Edge
struct ExtCSR {
    int64_t n = 0, m = 0;
    const int64_t* row = nullptr;                  // n+1 offsets
    const ExtEdge* adj = nullptr;                  // m entries, weight-sorted per vertex
    std::vector<int64_t> sources;
    std::string name;
    void* handle = nullptr;
};

// spec: "rmat:S:EF[:sym|dir]", a .hsg cache, SNAP .txt or DIMACS .gr.
bool ext_load(const char* spec, uint64_t seed, float wscale, const char* srcin, int nsrc,
              const char* cache_dir, ExtCSR* out);
void ext_release(ExtCSR* g);

// Parallel optimality certificate on any CSR: d[src] = 0, d[v] <= d[u] + w on every
// edge, and every reached v != src has a tight in-edge. Arithmetic in type D.
// edge(e, v, w) returns the destination and weight of edge e (any layout).
template <class OffT, class D, class EdgeFn>
inline bool ext_certify_fn(int64_t n, const OffT* off, EdgeFn edge, const D* d, int64_t src, D inf, int64_t* reached_out) {
    if (d[src] != D(0)) { fprintf(stderr, "[certify] d[src] != 0\n"); return false; }
    std::vector<uint8_t> tight((size_t)n, 0);
    std::atomic<long long> bad(0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t u = 0; u < n; ++u) {
        if (d[u] == inf) continue;
        for (OffT e = off[u]; e < off[u + 1]; ++e) {
            int64_t v; D w; edge((int64_t)e, v, w);
            D nd = (D)(d[u] + w);
            if (d[v] > nd) bad.fetch_add(1, std::memory_order_relaxed);
            else if (d[v] == nd && tight[v] == 0) tight[v] = 1;
        }
    }
    long long reached = 0, untight = 0;
#pragma omp parallel for reduction(+ : reached, untight)
    for (int64_t v = 0; v < n; ++v) {
        if (d[v] == inf) continue;
        ++reached;
        if (v != src && !tight[v]) ++untight;
    }
    if (reached_out) *reached_out = reached;
    if (bad.load() || untight)
        fprintf(stderr, "[certify] %lld violated edges, %lld reached vertices without a tight in-edge\n", bad.load(), untight);
    return bad.load() == 0 && untight == 0;
}
template <class OffT, class DstT, class WT, class D>
inline bool ext_certify(int64_t n, const OffT* off, const DstT* dst, const WT* w, const D* d, int64_t src, D inf,
                        int64_t* reached_out) {
    return ext_certify_fn(n, off, [&](int64_t e, int64_t& v, D& ww) { v = (int64_t)dst[e]; ww = (D)w[e]; }, d, src, inf, reached_out);
}

inline double ext_median(std::vector<double> v) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
inline double ext_mean(const std::vector<double>& v) {
    double s = 0; for (double x : v) s += x; return v.empty() ? -1 : s / v.size();
}

// One row in hetero_sssp's CSV schema, so summarize.py and make_plots.py read it.
inline void ext_csv_row(const std::string& path, const std::string& tag, const std::string& gname, int64_t n, int64_t m,
                        const std::string& method, const std::string& mem, int64_t src, const std::vector<double>& times,
                        int verified, int64_t reached, const std::string& note) {
    if (path.empty()) return;
    struct stat st;
    bool fresh = stat(path.c_str(), &st) != 0;
    FILE* f = fopen(path.c_str(), "a");
    if (!f) return;
    if (fresh)
        fprintf(f, "tag,graph,n,m,class,method,mem,src,runs,ms_median,ms_min,ms_mean,probe_ms,passes,relax_passes,buckets,"
                   "persist_passes,wide_passes,persist_launches,edges_relaxed,updates,reached,verified,mteps,param,final_delta,"
                   "mode,dev_edge_frac,note\n");
    if (times.empty())
        fprintf(f, "%s,%s,%lld,%lld,SOCIAL,%s,%s,%lld,0,,,,0,0,0,0,0,0,0,0,0,0,,0,0,0,external,0,%s\n", tag.c_str(),
                gname.c_str(), (long long)n, (long long)m, method.c_str(), mem.c_str(), (long long)src, note.c_str());
    else
        fprintf(f, "%s,%s,%lld,%lld,SOCIAL,%s,%s,%lld,%d,%.4f,%.4f,%.4f,0,0,0,0,0,0,0,0,0,%lld,%d,0,0,0,external,0,%s\n",
                tag.c_str(), gname.c_str(), (long long)n, (long long)m, method.c_str(), mem.c_str(), (long long)src,
                (int)times.size(), ext_median(times), *std::min_element(times.begin(), times.end()), ext_mean(times),
                (long long)reached, verified, note.c_str());
    fclose(f);
}
