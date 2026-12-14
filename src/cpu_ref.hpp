// =============================================================================
// CPU reference: sequential Dijkstra (binary heap) and a parallel exact
// optimality certificate for any distance array:
//   (1) d[src] == 0
//   (2) for every edge (u,v,w) with d[u] finite:  d[v] <= fl(d[u] + w)
//   (3) every finite d[v], v != src, is tight for some in-edge:
//       d[v] == fl(d[u] + w) for some u
//   (4) unreachable vertices stay INF
// With positive weights (1)-(3) imply d equals the exact float shortest-path
// distances, so the check is as strong as comparing against Dijkstra but runs
// in parallel in O(m) (usable on billion-edge graphs).
// =============================================================================
#pragma once
#include "graph.hpp"
#include <queue>

inline double dijkstra(const HostGraph& g, vid_t src, std::vector<float>& d) {
    WallTimer t;
    d.assign(g.n, INF_F); d[src] = 0.f;
    typedef std::pair<float, vid_t> PQE;
    std::priority_queue<PQE, std::vector<PQE>, std::greater<PQE>> pq;
    pq.push({0.f, src});
    while (!pq.empty()) {
        PQE top = pq.top(); pq.pop();
        float du = top.first; vid_t u = top.second;
        if (du > d[u]) continue;
        for (eid_t e = g.row[u]; e < g.row[u + 1]; ++e) {
            float nd = du + g.adj[e].w; vid_t v = g.adj[e].v;
            if (nd < d[v]) { d[v] = nd; pq.push({nd, v}); }
        }
    }
    return t.ms();
}

struct CertResult { int64_t violations = 0; int64_t reached = 0; bool ok = false; double ms = 0; };

// Works for directed and undirected graphs: pass 1 scans every out-edge
// (u -> v): checks (2) and marks v tight when d[v] == fl(d[u]+w); pass 2
// checks (1), (3).
inline CertResult certify(const HostGraph& g, vid_t src, const std::vector<float>& d) {
    WallTimer t; CertResult r;
    if ((int64_t)d.size() != g.n) { r.violations = -1; return r; }
    std::vector<std::atomic<uint8_t>> tight(g.n);
    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < g.n; ++v) tight[v].store(0, std::memory_order_relaxed);
    int64_t bad = 0, reached = 0;
    #pragma omp parallel for reduction(+:bad) schedule(dynamic, 4096)
    for (int64_t u = 0; u < g.n; ++u) {
        float du = d[u];
        if (du >= INF_F) continue;
        for (eid_t e = g.row[u]; e < g.row[u + 1]; ++e) {
            vid_t v = g.adj[e].v; float cand = du + g.adj[e].w;
            if (d[v] > cand) ++bad;                                           // (2)
            else if (d[v] == cand) tight[v].store(1, std::memory_order_relaxed);
        }
    }
    #pragma omp parallel for reduction(+:bad, reached) schedule(static)
    for (int64_t v = 0; v < g.n; ++v) {
        float dv = d[v];
        if (dv < INF_F) ++reached;
        if (v == src) { if (dv != 0.f) ++bad; continue; }                  // (1)
        if (dv < INF_F && !tight[v].load(std::memory_order_relaxed)) ++bad; // (3)
    }
    r.violations = bad; r.reached = reached; r.ok = (bad == 0); r.ms = t.ms();
    return r;
}

inline int64_t compare_dist(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return -1;
    int64_t bad = 0;
    #pragma omp parallel for reduction(+:bad)
    for (int64_t i = 0; i < (int64_t)a.size(); ++i) {
        bool ia = a[i] >= INF_F, ib = b[i] >= INF_F;
        if (ia != ib) { ++bad; continue; }
        if (!ia && a[i] != b[i]) ++bad;
    }
    return bad;
}
