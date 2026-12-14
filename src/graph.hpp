// =============================================================================
// Hetero-SSSP v4 -- host graph: loading, generation, caching, export
//
//  * CSR with 64-bit offsets and interleaved {dst, weight} adjacency.
//  * Every adjacency list is sorted by (weight, dst) ascending.  This lets the
//    GPU engine split light/heavy edges for ANY window bound with an early
//    break (no re-bucketing of edges when Delta adapts at run time).
//  * Undirected inputs are symmetrised, self loops and duplicate edges removed.
//  * Weights: deterministic hash of the unordered pair -> U[0.1, 1.0) (or the
//    original DIMACS integer weights with --orig-weights).
// =============================================================================
#pragma once
#include "common.cuh"
#include <omp.h>
#include <atomic>
#include <queue>
#include <random>
#include <stdexcept>
#include <sys/stat.h>

struct HostGraph {
    int64_t n = 0, m = 0;
    std::vector<eid_t> row;   // n+1
    Edge*  adj = nullptr;     // m
    size_t adj_cap = 0;       // allocated entries
    bool   pinned = false;    // cudaHostAlloc'ed (mapped) -> usable for zero-copy
    bool   symmetric = false; // every edge (u,v,w) has its reverse (v,u,w): enables leaf pruning
    std::string name;
    uint64_t seed = 1;

    HostGraph() = default;
    HostGraph(const HostGraph&) = delete;
    HostGraph& operator=(const HostGraph&) = delete;
    ~HostGraph() { release(); }

    void release();
    void alloc_adj(size_t cap, bool want_pinned);
    int64_t deg(int64_t u) const { return row[u + 1] - row[u]; }
};

// ---------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------
inline void HostGraph::alloc_adj(size_t cap, bool want_pinned) {
    release();
    adj_cap = cap;
    pinned  = false;
#ifdef __CUDACC__
    if (want_pinned) {
        WallTimer t;
        cudaError_t e = cudaHostAlloc((void**)&adj, std::max<size_t>(cap, 1) * sizeof(Edge),
                                      cudaHostAllocMapped | cudaHostAllocPortable);
        if (e == cudaSuccess) {
            pinned = true;
            fprintf(stderr, "[mem] pinned+mapped host adjacency: %.2f GB (%.1f ms)\n",
                    cap * sizeof(Edge) / 1e9, t.ms());
            return;
        }
        fprintf(stderr, "[mem] cudaHostAlloc(%.2f GB) failed (%s) -> pageable fallback\n",
                cap * sizeof(Edge) / 1e9, cudaGetErrorString(e));
        cudaGetLastError();
    }
#else
    (void)want_pinned;
#endif
    adj = (Edge*)malloc(std::max<size_t>(cap, 1) * sizeof(Edge));
    if (!adj) { fprintf(stderr, "out of host memory (%zu edges)\n", cap); exit(1); }
}

inline void HostGraph::release() {
    if (!adj) return;
#ifdef __CUDACC__
    if (pinned) { cudaFreeHost(adj); adj = nullptr; return; }
#endif
    free(adj);
    adj = nullptr;
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
inline bool file_exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
inline bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
inline std::string base_name(const std::string& p) {
    size_t s = p.find_last_of('/');
    std::string b = (s == std::string::npos) ? p : p.substr(s + 1);
    for (const char* ext : {".hsg", ".txt", ".gr", ".mtx", ".el"})
        if (ends_with(b, ext)) { b = b.substr(0, b.size() - strlen(ext)); break; }
    return b;
}

// sort one adjacency segment by (w, v)
inline void sort_by_weight(Edge* a, int64_t d) {
    std::sort(a, a + d, [](const Edge& x, const Edge& y) {
        return x.w < y.w || (x.w == y.w && x.v < y.v);
    });
}

// Dedup an adjacency segment (sorted by v first), drop self loops, assign
// weights, re-sort by weight. Returns new degree. If keep_w, existing weights
// are kept (min over duplicates).
inline int64_t finalize_segment(vid_t u, Edge* a, int64_t d, bool keep_w, uint64_t seed) {
    std::sort(a, a + d, [](const Edge& x, const Edge& y) {
        return x.v < y.v || (x.v == y.v && x.w < y.w);
    });
    int64_t k = 0;
    for (int64_t i = 0; i < d; ++i) {
        if (a[i].v == u) continue;                       // self loop
        if (k > 0 && a[k - 1].v == a[i].v) continue;     // duplicate (keeps min w)
        a[k++] = a[i];
    }
    if (!keep_w) for (int64_t i = 0; i < k; ++i) a[i].w = edge_weight(u, a[i].v, seed);
    sort_by_weight(a, k);
    return k;
}

// Sequential in-place compaction of segments (new offsets <= old offsets).
inline void compact_segments(HostGraph& g, const std::vector<eid_t>& old_row,
                             const std::vector<int64_t>& newdeg) {
    int64_t n = g.n;
    g.row.assign(n + 1, 0);
    for (int64_t u = 0; u < n; ++u) g.row[u + 1] = g.row[u] + newdeg[u];
    for (int64_t u = 0; u < n; ++u) {
        if (newdeg[u] && g.row[u] != old_row[u])
            memmove(g.adj + g.row[u], g.adj + old_row[u], newdeg[u] * sizeof(Edge));
    }
    g.m = g.row[n];
}

// Build CSR from an edge list. el entries are (u,v[,w]).
struct RawEdge { vid_t u, v; float w; };

inline void build_csr(HostGraph& g, int64_t n, std::vector<RawEdge>& el, bool symmetrize,
                      bool keep_w, uint64_t seed, bool pinned) {
    WallTimer t;
    g.n = n; g.seed = seed;
    std::vector<std::atomic<int64_t>> cnt(n);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) cnt[i].store(0, std::memory_order_relaxed);
    const int64_t E = (int64_t)el.size();
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < E; ++i) {
        if (el[i].u == el[i].v) continue;
        cnt[el[i].u].fetch_add(1, std::memory_order_relaxed);
        if (symmetrize) cnt[el[i].v].fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<eid_t> old_row(n + 1, 0);
    for (int64_t u = 0; u < n; ++u) old_row[u + 1] = old_row[u] + cnt[u].load();
    int64_t raw = old_row[n];
    g.alloc_adj((size_t)raw, pinned);
    #pragma omp parallel for schedule(static)
    for (int64_t u = 0; u < n; ++u) cnt[u].store(old_row[u], std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < E; ++i) {
        const RawEdge& r = el[i];
        if (r.u == r.v) continue;
        int64_t p = cnt[r.u].fetch_add(1, std::memory_order_relaxed);
        g.adj[p].v = r.v; g.adj[p].w = r.w;
        if (symmetrize) {
            int64_t q = cnt[r.v].fetch_add(1, std::memory_order_relaxed);
            g.adj[q].v = r.u; g.adj[q].w = r.w;
        }
    }
    std::vector<RawEdge>().swap(el);           // free the edge list
    g.symmetric = symmetrize;
    std::vector<int64_t> newdeg(n);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t u = 0; u < n; ++u)
        newdeg[u] = finalize_segment((vid_t)u, g.adj + old_row[u], old_row[u + 1] - old_row[u], keep_w, seed);
    compact_segments(g, old_row, newdeg);
    fprintf(stderr, "[build] CSR n=%lld m=%lld (raw %lld) in %.1f ms\n",
            (long long)g.n, (long long)g.m, (long long)raw, t.ms());
}

// ---------------------------------------------------------------------------
// fast text parsing
// ---------------------------------------------------------------------------
struct FileBuf {
    std::vector<char> data;
    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END); long long sz = ftello(f); fseek(f, 0, SEEK_SET);
        data.resize((size_t)sz + 1);
        size_t rd = fread(data.data(), 1, (size_t)sz, f);
        fclose(f);
        data.resize(rd + 1); data[rd] = '\0';
        return true;
    }
};
inline const char* skip_ws(const char* p, const char* e) { while (p < e && (*p == ' ' || *p == '\t' || *p == '\r')) ++p; return p; }
inline const char* next_line(const char* p, const char* e) { while (p < e && *p != '\n') ++p; return p < e ? p + 1 : e; }
inline const char* parse_u64(const char* p, const char* e, uint64_t& out, bool& ok) {
    p = skip_ws(p, e); uint64_t x = 0; const char* s = p;
    while (p < e && *p >= '0' && *p <= '9') { x = x * 10 + (uint64_t)(*p - '0'); ++p; }
    ok = (p != s); out = x; return p;
}

// SNAP edge list: "u v" per line, '#' comments. Treated as undirected.
inline bool load_snap(HostGraph& g, const std::string& path, uint64_t seed, bool pinned) {
    WallTimer t;
    FileBuf fb; if (!fb.load(path)) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    const char* p = fb.data.data(); const char* e = p + fb.data.size() - 1;
    std::vector<RawEdge> el; el.reserve(fb.data.size() / 14);
    uint64_t maxv = 0;
    while (p < e) {
        if (*p == '#' || *p == '%' || *p == '\n') { p = next_line(p, e); continue; }
        uint64_t a, b; bool ok1, ok2;
        p = parse_u64(p, e, a, ok1); p = parse_u64(p, e, b, ok2);
        if (ok1 && ok2) { el.push_back({(vid_t)a, (vid_t)b, 0.f}); maxv = std::max(maxv, std::max(a, b)); }
        p = next_line(p, e);
    }
    fprintf(stderr, "[io] %s: %zu edges parsed in %.1f ms\n", path.c_str(), el.size(), t.ms());
    build_csr(g, (int64_t)maxv + 1, el, /*symmetrize=*/true, /*keep_w=*/false, seed, pinned);
    return true;
}

// DIMACS shortest-path .gr: "p sp n m", "a u v w" (1-indexed arcs).
inline bool load_dimacs(HostGraph& g, const std::string& path, uint64_t seed, bool orig_w, bool pinned) {
    WallTimer t;
    FileBuf fb; if (!fb.load(path)) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    const char* p = fb.data.data(); const char* e = p + fb.data.size() - 1;
    std::vector<RawEdge> el; int64_t n = 0;
    while (p < e) {
        if (*p == 'p') {
            const char* q = p + 1; while (q < e && (*q == ' ')) ++q;
            while (q < e && *q != ' ') ++q;                // "sp"
            uint64_t nn, mm; bool o1, o2;
            q = parse_u64(q, e, nn, o1); q = parse_u64(q, e, mm, o2);
            n = (int64_t)nn; el.reserve(mm);
        } else if (*p == 'a') {
            uint64_t a, b, w; bool o1, o2, o3;
            const char* q = parse_u64(p + 1, e, a, o1); q = parse_u64(q, e, b, o2); q = parse_u64(q, e, w, o3);
            if (o1 && o2) el.push_back({(vid_t)(a - 1), (vid_t)(b - 1), o3 ? (float)w : 1.f});
        }
        p = next_line(p, e);
    }
    fprintf(stderr, "[io] %s: n=%lld, %zu arcs parsed in %.1f ms\n", path.c_str(), (long long)n, el.size(), t.ms());
    // arcs are already present in both directions -> symmetrize anyway (dedup removes the copies)
    build_csr(g, n, el, /*symmetrize=*/true, orig_w, seed, pinned);
    return true;
}

// ---------------------------------------------------------------------------
// R-MAT (Graph500 parameters), generated straight into CSR in two passes.
// Labels are scrambled with an affine bijection (Graph500-style).
// ---------------------------------------------------------------------------
struct SplitMix { uint64_t s; HD uint64_t next() { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); } };

inline void rmat_edge(SplitMix& r, int scale, uint64_t& s, uint64_t& t) {
    const uint32_t A = (uint32_t)(0.57 * 65536), AB = (uint32_t)(0.76 * 65536), ABC = (uint32_t)(0.95 * 65536);
    s = 0; t = 0; uint64_t bits = 0; int avail = 0;
    for (int l = scale - 1; l >= 0; --l) {
        if (avail == 0) { bits = r.next(); avail = 4; }
        uint32_t x = (uint32_t)(bits & 0xFFFF); bits >>= 16; --avail;
        if (x < A) {} else if (x < AB) t |= (1ULL << l); else if (x < ABC) s |= (1ULL << l);
        else { s |= (1ULL << l); t |= (1ULL << l); }
    }
}

inline void build_rmat(HostGraph& g, int scale, int ef, bool sym, uint64_t seed, bool pinned) {
    WallTimer t;
    const int64_t n = 1LL << scale;
    const int64_t mgen = n * (int64_t)ef;
    const uint64_t mask = (uint64_t)n - 1;
    const uint64_t pa = (mix64(seed * 7 + 1) | 1ULL) & mask, pb = mix64(seed * 13 + 5) & mask;  // affine bijection
    auto perm = [&](uint64_t x) { return (x * pa + pb) & mask; };
    const int64_t CH = 1 << 16, nch = (mgen + CH - 1) / CH;
    g.n = n; g.seed = seed; g.symmetric = sym; g.name = "rmat" + std::to_string(scale) + "_ef" + std::to_string(ef) + (sym ? "_sym" : "_dir");
    fprintf(stderr, "[rmat] scale=%d ef=%d sym=%d: n=%lld, generating %lld edges\n", scale, ef, (int)sym, (long long)n, (long long)mgen);

    std::vector<std::atomic<int64_t>> cnt(n);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) cnt[i].store(0, std::memory_order_relaxed);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t c = 0; c < nch; ++c) {
        SplitMix r{mix64(seed ^ (0xA5A5ULL + (uint64_t)c * 0x9E3779B97F4A7C15ULL))};
        int64_t e1 = std::min(mgen, (c + 1) * CH);
        for (int64_t i = c * CH; i < e1; ++i) {
            uint64_t s, d; rmat_edge(r, scale, s, d); s = perm(s); d = perm(d);
            if (s == d) continue;
            cnt[s].fetch_add(1, std::memory_order_relaxed);
            if (sym) cnt[d].fetch_add(1, std::memory_order_relaxed);
        }
    }
    std::vector<eid_t> old_row(n + 1, 0);
    for (int64_t u = 0; u < n; ++u) old_row[u + 1] = old_row[u] + cnt[u].load();
    const int64_t raw = old_row[n];
    fprintf(stderr, "[rmat] pass1 done (%.1f ms), raw directed edges=%lld (%.2f GB)\n", t.ms(), (long long)raw, raw * 8.0 / 1e9);
    g.alloc_adj((size_t)raw, pinned);
    #pragma omp parallel for schedule(static)
    for (int64_t u = 0; u < n; ++u) cnt[u].store(old_row[u], std::memory_order_relaxed);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t c = 0; c < nch; ++c) {
        SplitMix r{mix64(seed ^ (0xA5A5ULL + (uint64_t)c * 0x9E3779B97F4A7C15ULL))};
        int64_t e1 = std::min(mgen, (c + 1) * CH);
        for (int64_t i = c * CH; i < e1; ++i) {
            uint64_t s, d; rmat_edge(r, scale, s, d); s = perm(s); d = perm(d);
            if (s == d) continue;
            int64_t p = cnt[s].fetch_add(1, std::memory_order_relaxed);
            g.adj[p].v = (vid_t)d; g.adj[p].w = 0.f;
            if (sym) { int64_t q = cnt[d].fetch_add(1, std::memory_order_relaxed); g.adj[q].v = (vid_t)s; g.adj[q].w = 0.f; }
        }
    }
    std::vector<std::atomic<int64_t>>().swap(cnt);
    fprintf(stderr, "[rmat] pass2 done (%.1f ms)\n", t.ms());
    std::vector<int64_t> newdeg(n);
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t u = 0; u < n; ++u)
        newdeg[u] = finalize_segment((vid_t)u, g.adj + old_row[u], old_row[u + 1] - old_row[u], false, seed);
    compact_segments(g, old_row, newdeg);
    fprintf(stderr, "[rmat] CSR n=%lld m=%lld (%.2f GB adjacency) in %.1f ms\n",
            (long long)g.n, (long long)g.m, g.m * 8.0 / 1e9, t.ms());
}

// ---------------------------------------------------------------------------
// binary cache (.hsg)
// ---------------------------------------------------------------------------
struct HsgHeader { char magic[8]; int64_t n, m; uint64_t seed; int64_t flags; };

inline bool save_hsg(const HostGraph& g, const std::string& path) {
    // Robust write: every fwrite, fflush and fclose is checked (a full disk or
    // quota must not leave an empty/partial cache behind), then atomic rename.
    WallTimer t;
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) { fprintf(stderr, "[io] cannot create %s\n", tmp.c_str()); return false; }
    HsgHeader h; memcpy(h.magic, "HSSG004", 8); h.n = g.n; h.m = g.m; h.seed = g.seed; h.flags = g.symmetric ? 1 : 0;
    bool ok = fwrite(&h, sizeof(h), 1, f) == 1;
    ok = ok && fwrite(g.row.data(), sizeof(eid_t), g.n + 1, f) == (size_t)(g.n + 1);
    ok = ok && fwrite(g.adj, sizeof(Edge), g.m, f) == (size_t)g.m;
    ok = ok && fflush(f) == 0 && !ferror(f);
    ok = (fclose(f) == 0) && ok;
    struct stat stt;
    size_t want = sizeof(h) + (size_t)(g.n + 1) * sizeof(eid_t) + (size_t)g.m * sizeof(Edge);
    ok = ok && stat(tmp.c_str(), &stt) == 0 && (size_t)stt.st_size == want;
    if (ok) ok = rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) { remove(tmp.c_str()); fprintf(stderr, "[io] FAILED to write %s (disk full or quota?) -> no cache\n", path.c_str()); return false; }
    fprintf(stderr, "[io] wrote %s (%.2f GB) in %.1f ms\n", path.c_str(), want / 1e9, t.ms());
    return true;
}

inline bool load_hsg(HostGraph& g, const std::string& path, bool pinned) {
    WallTimer t;
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
    HsgHeader h;
    if (fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, "HSSG004", 8) != 0) { fclose(f); fprintf(stderr, "[io] %s: not a valid .hsg\n", path.c_str()); return false; }
    g.n = h.n; g.m = h.m; g.seed = h.seed; g.symmetric = (h.flags & 1) != 0;
    g.row.resize(g.n + 1);
    bool ok = fread(g.row.data(), sizeof(eid_t), g.n + 1, f) == (size_t)(g.n + 1);
    g.alloc_adj((size_t)g.m, pinned);
    ok = ok && fread(g.adj, sizeof(Edge), g.m, f) == (size_t)g.m;
    fclose(f);
    if (!ok) { fprintf(stderr, "[io] %s is truncated\n", path.c_str()); return false; }
    fprintf(stderr, "[io] loaded %s: n=%lld m=%lld in %.1f ms\n", path.c_str(), (long long)g.n, (long long)g.m, t.ms());
    return ok;
}

// ---------------------------------------------------------------------------
// Matrix-Market export for Gunrock (general, real, 1-indexed, all directed
// edges written explicitly so Gunrock builds exactly the same CSR).
// ---------------------------------------------------------------------------
inline bool export_mtx(const HostGraph& g, const std::string& path) {
    WallTimer t;
    FILE* f = fopen(path.c_str(), "wb"); if (!f) return false;
    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%% exported by hetero_sssp (seed %llu)\n", (unsigned long long)g.seed);
    fprintf(f, "%lld %lld %lld\n", (long long)g.n, (long long)g.n, (long long)g.m);
    const int64_t BATCH_V = 1 << 16;
    int nt = omp_get_max_threads();
    std::vector<std::string> bufs(nt);
    for (int64_t v0 = 0; v0 < g.n; v0 += BATCH_V * nt) {
        #pragma omp parallel num_threads(nt)
        {
            int tid = omp_get_thread_num();
            std::string& b = bufs[tid]; b.clear();
            int64_t a = v0 + tid * BATCH_V, z = std::min(g.n, a + BATCH_V);
            char line[96];
            for (int64_t u = a; u < z; ++u)
                for (int64_t e = g.row[u]; e < g.row[u + 1]; ++e) {
                    int len = snprintf(line, sizeof(line), "%lld %d %.9g\n", (long long)u + 1, g.adj[e].v + 1, (double)g.adj[e].w);
                    b.append(line, len);
                }
        }
        for (int i = 0; i < nt; ++i) fwrite(bufs[i].data(), 1, bufs[i].size(), f);
    }
    fclose(f);
    fprintf(stderr, "[io] wrote %s in %.1f ms\n", path.c_str(), t.ms());
    return true;
}

// ---------------------------------------------------------------------------
// Graph stats + source selection
// ---------------------------------------------------------------------------
struct GraphStats { double avg_deg = 0; int64_t max_deg = 0; int64_t isolated = 0; double w_mean = 0; float w_min = 0, w_max = 0; };

inline GraphStats graph_stats(const HostGraph& g) {
    GraphStats s; int64_t mx = 0, iso = 0;
    #pragma omp parallel for reduction(max:mx) reduction(+:iso) schedule(static)
    for (int64_t u = 0; u < g.n; ++u) { int64_t d = g.deg(u); mx = std::max(mx, d); iso += (d == 0); }
    s.max_deg = mx; s.isolated = iso; s.avg_deg = g.n ? (double)g.m / g.n : 0;
    // weight sample
    SplitMix r{g.seed ^ 0x77ULL}; double sum = 0; float mn = INF_F, mxw = 0; int k = 0;
    for (int i = 0; i < 65536 && g.m > 0; ++i) { float w = g.adj[r.next() % (uint64_t)g.m].w; sum += w; mn = std::min(mn, w); mxw = std::max(mxw, w); ++k; }
    s.w_mean = k ? sum / k : 1.0; s.w_min = mn; s.w_max = mxw;
    return s;
}

// One-time preprocessing cost of Hetero-SSSP's graph format: sorting every
// adjacency list by weight (measured on a copy restored to neighbour-id order).
// Reported separately, like CSR construction for every framework.
inline double measure_presort(const HostGraph& g) {
    if (g.m > (int64_t)1500000000) return -1;   // skip on out-of-core sized graphs
    std::vector<Edge> tmp(g.adj, g.adj + g.m);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t u = 0; u < g.n; ++u)
        std::sort(tmp.data() + g.row[u], tmp.data() + g.row[u + 1], [](const Edge& a, const Edge& b) { return a.v < b.v; });
    WallTimer t;
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t u = 0; u < g.n; ++u) sort_by_weight(tmp.data() + g.row[u], g.row[u + 1] - g.row[u]);
    return t.ms();
}

// bounded BFS: returns number of vertices reached (stops at 'limit')
inline int64_t bounded_reach(const HostGraph& g, vid_t s, int64_t limit, std::vector<uint8_t>& mark, std::vector<vid_t>& touched) {
    touched.clear(); std::vector<vid_t> q; q.push_back(s); mark[s] = 1; touched.push_back(s);
    size_t h = 0;
    while (h < q.size() && (int64_t)touched.size() < limit) {
        vid_t u = q[h++];
        for (eid_t e = g.row[u]; e < g.row[u + 1] && (int64_t)touched.size() < limit; ++e) {
            vid_t v = g.adj[e].v; if (!mark[v]) { mark[v] = 1; touched.push_back(v); q.push_back(v); }
        }
    }
    int64_t r = (int64_t)touched.size();
    for (vid_t v : touched) mark[v] = 0;
    return r;
}

// Random sources with degree > 0 that are not in tiny components.
inline std::vector<vid_t> pick_sources(const HostGraph& g, int k, uint64_t seed) {
    std::vector<vid_t> out; std::vector<uint8_t> mark(g.n, 0); std::vector<vid_t> touched;
    SplitMix r{mix64(seed ^ 0x5EEDULL)};
    int64_t need = std::min<int64_t>(1000, std::max<int64_t>(2, g.n / 100));
    for (int tries = 0; (int)out.size() < k && tries < 100000; ++tries) {
        vid_t s = (vid_t)(r.next() % (uint64_t)g.n);
        if (g.deg(s) == 0) continue;
        if (bounded_reach(g, s, need, mark, touched) < need) continue;
        if (std::find(out.begin(), out.end(), s) != out.end()) continue;
        out.push_back(s);
    }
    return out;
}
