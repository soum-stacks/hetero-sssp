// =============================================================================
// Topology probe (CPU, bounded) + parameter selection
//   * sampled degree/weight statistics + BFS limited to depth 20 / 4096 touched
//     vertices -> estimated depth and frontier growth rate (all timed)
//   * classification (paper Sec. 3.1):
//       SOCIAL  if (shallow: depth < 30 and growth > 2) or (scale-free: maxdeg > 20*avgdeg)
//       ROAD    otherwise
//   * the class selects the initial window Delta0, the parallelism floor p
//     (par_lo: Delta grows until a bucket feeds >= p vertices per pass) and the
//     executor thresholds; Delta is then re-tuned at every bucket boundary.
// =============================================================================
#pragma once
#include "graph.hpp"
#include "sssp_control.h"

struct Topology {
    bool social = false; int depth = 0; double growth = 1; int64_t probe_reached = 0; double ms = 0;
    double avg_deg = 0; int64_t max_deg = 0; double w_mean = 0.55; float w_min = 0.1f;
    double leaf_frac = 0;   // sampled share of degree-1 vertices among non-isolated ones
    const char* cls() const { return social ? "SOCIAL" : "ROAD"; }
};

struct ProbeScratch { std::vector<uint8_t> mark; std::vector<vid_t> touched, cur, nxt; };

// The whole probe is timed and counted in Hetero-SSSP's reported time:
//   * avg degree = m/n (O(1)); max degree and edge weights are ESTIMATED from
//     2048 random vertices / edges plus every vertex the BFS expands
//     (no O(n) pass over the graph)
//   * BFS from the source, depth <= 20, at most `budget` touched vertices
//     (budget checked inside the adjacency loop, so hubs cannot blow it up)
inline Topology topology_probe(const HostGraph& g, vid_t src, ProbeScratch& ps,
                               int max_depth = 20, int64_t budget = 4096) {
    if ((int64_t)ps.mark.size() != g.n) ps.mark.assign(g.n, 0);   // one-time scratch allocation (not algorithmic work)
    WallTimer t; Topology tp;
    tp.avg_deg = g.n ? (double)g.m / g.n : 0;
    SplitMix r{0x9E3779B97F4A7C15ULL ^ (uint64_t)src};
    int64_t mx = 0; double ws = 0; float wmin = INF_F; int wk = 0;
    int nz = 0, n1 = 0;
    for (int i = 0; i < 2048 && g.n > 0; ++i) { int64_t v = (int64_t)(r.next() % (uint64_t)g.n); int64_t d = g.deg(v); mx = std::max(mx, d); nz += (d > 0); n1 += (d == 1); }
    tp.leaf_frac = nz ? (double)n1 / nz : 0.0;
    for (int i = 0; i < 2048 && g.m > 0; ++i) { float w = g.adj[r.next() % (uint64_t)g.m].w; ws += w; wmin = std::min(wmin, w); ++wk; }
    tp.w_mean = wk ? ws / wk : 1.0; tp.w_min = wk ? wmin : 1.0f;
    ps.touched.clear(); ps.cur.clear(); ps.nxt.clear();
    ps.cur.push_back(src); ps.mark[src] = 1; ps.touched.push_back(src);
    std::vector<int64_t> lv; lv.push_back(1);
    int depth = 0; bool budget_hit = false;
    while (!ps.cur.empty() && depth < max_depth && !budget_hit) {
        ps.nxt.clear();
        for (vid_t u : ps.cur) {
            mx = std::max(mx, g.deg(u));
            for (eid_t e = g.row[u]; e < g.row[u + 1]; ++e) {
                vid_t v = g.adj[e].v;
                if (!ps.mark[v]) { ps.mark[v] = 1; ps.touched.push_back(v); ps.nxt.push_back(v);
                                   if ((int64_t)ps.touched.size() >= budget) { budget_hit = true; break; } }
            }
            if (budget_hit) break;
        }
        if (ps.nxt.empty()) break;
        lv.push_back((int64_t)ps.nxt.size());
        std::swap(ps.cur, ps.nxt); ++depth;
    }
    for (vid_t v : ps.touched) ps.mark[v] = 0;
    tp.depth = depth; tp.probe_reached = (int64_t)ps.touched.size(); tp.max_deg = mx;
    double gsum = 0; int gc = 0;
    for (size_t i = 1; i < lv.size() && i <= 6; ++i) if (lv[i - 1] > 0) { gsum += (double)lv[i] / lv[i - 1]; ++gc; }
    tp.growth = gc ? gsum / gc : 1.0;
    bool shallow = (depth < 30 && tp.growth > 2.0) || (budget_hit && depth < 10);
    bool scalefree = (double)mx > 20.0 * std::max(1.0, tp.avg_deg);
    tp.social = shallow || scalefree;
    tp.ms = t.ms();
    return tp;
}

struct Tunables {   // CLI overrides (negative = automatic)
    float delta0 = -1, delta_k = -1, red_hi = -1, grow = -1, shrink = -1;
    int mode = -1, p_target = -1, par_lo = -1, wide_on = -1, wide_off = -1, warp_t = -1, block_t = -1, huge_t = -1;
    int adapt = -1, persist = -1, wide = -1, defer = -1, tiers = -1, leaf = -1, host_full = -1;
};

inline Params make_params(const Topology& tp, int64_t n, const Tunables& T) {
    Params p{};
    p.warp_t = 32; p.block_t = 512; p.huge_t = 1 << 15;
    p.tiers = 1; p.defer_heavy = 1; p.adapt = 1; p.allow_persist = 1; p.allow_wide = 1;
    p.red_hi = 1.5f; p.grow = 1.25f; p.shrink = 0.8f;
    // Lists read over PCIe (zero-copy / host part of hybrid) shorter than the block tier
    // (512 edges) are relaxed whole in the light pass: for them the light/heavy split costs a
    // scattered boundary search and a second partial read of the same few PCIe lines, more
    // than the re-relaxation it saves. Longer host lists keep the split (rmat27, ooct2:
    // whole lists cost +9% edges and +11% time on degree-aware hybrid, whose host lists are
    // >= 2489 edges; on id-prefix hybrid, mean host list 67, whole lists were 1.28x faster).
    // Only affects host-resident lists (none in device mode).
    p.host_full = 512;
    // Leaf pruning saves a queue slot per leaf but adds a dependent load to every
    // update. On road graphs (latency-bound passes) it cost up to 16% in run 2; on
    // social graphs it pays once leaves are a sizeable share (runs 2-4: wiki-Talk 74%
    // leaves -22%, LiveJournal 23% -6%; neutral at 18%, +3% on com-orkut at 2%).
    p.prune_leaves = (tp.social && tp.leaf_frac >= 0.2) ? 1 : 0;
    const float wm = (float)tp.w_mean;
    if (!tp.social) {
        p.mode = MODE_DELTA;
        float k = T.delta_k > 0 ? T.delta_k : 16.0f;
        p.delta0 = k * wm / (float)std::max(1.0, tp.avg_deg);
        p.par_lo = 2048; p.wide_on = 1 << 17; p.wide_off = 1 << 15;
        p.red_hi = 3.0f;   // run-2 sweep: tolerating more re-processing gives fewer, fuller passes
        // Low degree: few heavy edges to save, but deferral costs an extra pass in each of
        // thousands of buckets. Run 3: no deferral was 4-13% faster on all five road graphs.
        p.defer_heavy = 0;
        p.p_target = 1 << 16;
    } else {
        p.mode = MODE_DELTA;          // adaptive Delta; p-windows kept as ablation (Hetero-PMode)
        // Denser graphs re-relax more edges per vertex inside a wide bucket, so start
        // narrower: Delta0 = w_mean * min(0.75, 4/sqrt(avg degree)) (orkut 0.46, others 0.75;
        // run-3 sweep: 0.75 w_mean was 17% faster than w_mean on wiki-Talk, neutral elsewhere)
        p.delta0 = wm * (float)std::min(0.75, 4.0 / std::sqrt(std::max(1.0, tp.avg_deg)));
        p.p_target = (int)std::max<int64_t>(1 << 16, n / 32);
        p.par_lo = 1 << 15; p.wide_on = 1 << 14; p.wide_off = 1 << 12;
    }
    // Small graphs (< 2M edges): the whole solve fits one persistent launch; wide
    // launches and executor switches only add overhead (run 3: p2p-Gnutella31 0.33 vs 0.42 ms)
    if (tp.avg_deg * (double)n < (double)(1 << 21)) p.allow_wide = 0;
    p.delta_min = std::max(1e-6f, 0.5f * tp.w_min);
    p.delta_max = 64.0f * wm;
    if (T.delta0 > 0) p.delta0 = T.delta0;
    if (T.mode >= 0) p.mode = T.mode;
    if (T.p_target > 0) p.p_target = T.p_target;
    if (T.par_lo > 0) p.par_lo = T.par_lo;
    if (T.red_hi > 0) p.red_hi = T.red_hi;
    if (T.grow > 0) p.grow = T.grow;
    if (T.shrink > 0) p.shrink = T.shrink;
    if (T.wide_on > 0) p.wide_on = T.wide_on;
    if (T.wide_off > 0) p.wide_off = T.wide_off;
    if (T.warp_t > 0) p.warp_t = T.warp_t;
    if (T.block_t > 0) p.block_t = T.block_t;
    if (T.huge_t > 0) p.huge_t = T.huge_t;
    if (T.adapt >= 0) p.adapt = T.adapt;
    if (T.persist >= 0) p.allow_persist = T.persist;
    if (T.wide >= 0) p.allow_wide = T.wide;
    if (T.defer >= 0) p.defer_heavy = T.defer;
    if (T.tiers >= 0) p.tiers = T.tiers;
    if (T.leaf >= 0) p.prune_leaves = T.leaf;
    if (T.host_full >= 0) p.host_full = T.host_full;
    p.delta0 = std::min(std::max(p.delta0, p.delta_min), p.delta_max);
    if (p.wide_off > p.wide_on) p.wide_off = p.wide_on;
    p.n = (int)n;
    return p;
}
