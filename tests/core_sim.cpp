// CPU simulation of the Hetero-SSSP pass semantics (same control_update as the
// GPU), executing every pass's work items in a random order (one valid GPU
// interleaving). Verifies exact equality with Dijkstra over many graphs/modes.
// Build: g++ -O2 -std=c++17 -fopenmp -I../src core_sim.cpp -o core_sim
#include "graph.hpp"
#include "sssp_control.h"
#include "cpu_ref.hpp"
#include "probe.hpp"
#include <random>

struct Sim {
    const HostGraph& g; std::vector<float> dist; std::vector<int> qstamp, fstamp, sstamp;
    std::vector<int> Q[2], P[2], S; std::mt19937_64 rng;
    long long relax = 0; bool prune = false;
    std::vector<uint8_t> host; int host_full = 0;        // host-resident lists (hybrid / zero-copy) shorter than this: whole
    Sim(const HostGraph& G, uint64_t seed) : g(G), rng(seed) {}

    PassOut o;
    void pushQ(const Ctrl& c, int v) {
        if (qstamp[v] != c.pass) { qstamp[v] = c.pass; Q[c.qsel ^ 1].push_back(v); o.qcnt++; }
    }
    void pushP(int v, float nd, int stamp, std::vector<int>& buf) {
        if (fstamp[v] != stamp) { fstamp[v] = stamp; buf.push_back(v); o.pcnt++; }
        if (nd < bits_to_f(o.pmin_bits)) o.pmin_bits = f_to_bits(nd);
    }
    void relax_target(const Ctrl& c, int kind, int v, float nd, std::vector<int>& pout, int pstamp) {
        relax++;
        if (nd < dist[v]) {
            dist[v] = nd; o.upd++;
            if (prune && g.deg(v) == 1) return;      // leaf: final, never queued
            bool toQ = kind == 0 ? true : kind == 1 ? (nd < c.hi) : (nd < c.hi_next);
            if (toQ) pushQ(c, v); else pushP(v, nd, pstamp, pout);
        }
    }
    void sample_quantile(const Ctrl& c, const Params& p) {
        int np = c.np; std::vector<float> sv(256);
        for (int i = 0; i < 256; ++i) {
            float d = INF_F;
            if (np > 0) { long long pos = (long long)i * np / 256; float dv = dist[P[c.psel][pos]]; d = dv >= c.hi ? dv : INF_F; }
            sv[i] = d;
        }
        int valid = 0; for (float d : sv) valid += d < INF_F;
        std::sort(sv.begin(), sv.end());
        if (valid > 0) { long long idx = (long long)valid * p.p_target / std::max(np, 1); if (idx >= valid) idx = valid - 1; o.quant_bits = f_to_bits(sv[idx]); }
    }
    void run_pass(const Ctrl& c, const Params& p) {
        passout_reset(o);
        if (c.type == PASS_RELAX) {
            if (c.mode == MODE_P && c.np > p.p_target) sample_quantile(c, p);
            std::vector<int> items(Q[c.qsel].begin(), Q[c.qsel].begin() + c.nq);
            std::shuffle(items.begin(), items.end(), rng);
            Q[c.qsel ^ 1].clear();
            P[c.psel].resize(c.np);
            int kind = p.defer_heavy ? 0 : 1;
            for (int u : items) {
                float du = dist[u];
                if (sstamp[u] != c.epoch) { sstamp[u] = c.epoch; S.resize(c.ns + o.scnt); S.push_back(u); o.scnt++; }
                const bool whole = !host.empty() && host[u] && g.deg(u) < host_full;
                const int k = whole ? 1 : kind;                     // short host list: whole list, K_ALL semantics
                for (eid_t e = g.row[u]; e < g.row[u + 1]; ++e) {
                    float nd = du + g.adj[e].w;
                    if (k == 0 && nd >= c.hi) break;
                    relax_target(c, k, g.adj[e].v, nd, P[c.psel], c.epoch);
                }
            }
        } else {
            std::vector<int>& pout = P[c.psel ^ 1]; pout.clear(); Q[c.qsel ^ 1].clear();
            // emulate concurrency: interleave heavy items and split items randomly
            std::vector<std::pair<int,int>> work;   // (0,u)=heavy, (1,v)=split
            if (c.type == PASS_HEAVY_SPLIT && p.defer_heavy) for (int i = 0; i < c.ns; ++i) work.push_back({0, S[i]});
            for (int i = 0; i < c.np; ++i) work.push_back({1, P[c.psel][i]});
            std::shuffle(work.begin(), work.end(), rng);
            for (auto& w : work) {
                if (w.first == 0) {
                    int u = w.second; float du = dist[u];
                    if (!host.empty() && host[u] && g.deg(u) < host_full) continue;   // relaxed whole in the light pass
                    for (eid_t e = g.row[u + 1] - 1; e >= g.row[u]; --e) {
                        float nd = du + g.adj[e].w;
                        if (nd < c.hi) break;
                        relax_target(c, 2, g.adj[e].v, nd, pout, c.epoch + 1);
                    }
                } else {
                    int v = w.second; float d = dist[v];
                    if (d < c.hi) continue;
                    if (d < c.hi_next) pushQ(c, v);
                    else pushP(v, d, c.epoch + 1, pout);
                }
            }
            S.clear();
        }
    }
    void solve(int src, Params p, Ctrl& c) {
        prune = p.prune_leaves && g.symmetric;
        host_full = host.empty() ? 0 : p.host_full;
        dist.assign(g.n, INF_F); dist[src] = 0;
        qstamp.assign(g.n, 0); fstamp.assign(g.n, 0); sstamp.assign(g.n, 0);
        Q[0] = {src}; Q[1].clear(); P[0].clear(); P[1].clear(); S.clear();
        ctrl_init(c, p);
        int guard = 0;
        while (c.type != PASS_DONE) {
            run_pass(c, p);
            control_update(c, o, p);
            if (++guard > 50000000) { printf("no termination!\n"); exit(1); }
        }
    }
};

static void make_grid(HostGraph& g, int W, int H, uint64_t seed, double drop) {
    std::vector<RawEdge> el; std::mt19937_64 r(seed);
    auto id = [&](int x, int y) { return y * W + x; };
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        if (x + 1 < W && (r() % 1000) >= drop * 1000) el.push_back({id(x, y), id(x + 1, y), 0});
        if (y + 1 < H && (r() % 1000) >= drop * 1000) el.push_back({id(x, y), id(x, y + 1), 0});
    }
    build_csr(g, (int64_t)W * H, el, true, false, seed, false);
}
static void make_random(HostGraph& g, int n, int m, uint64_t seed) {
    std::vector<RawEdge> el; std::mt19937_64 r(seed);
    for (int i = 0; i < m; ++i) el.push_back({(vid_t)(r() % n), (vid_t)(r() % n), 0});
    build_csr(g, n, el, true, false, seed, false);
}

int main() {
    int fails = 0, tests = 0;
    std::vector<HostGraph*> gs;
    { auto* g = new HostGraph; make_grid(*g, 120, 90, 1, 0.0); g->name = "grid"; gs.push_back(g); }
    { auto* g = new HostGraph; make_grid(*g, 150, 60, 2, 0.35); g->name = "grid-holes"; gs.push_back(g); }
    { auto* g = new HostGraph; build_rmat(*g, 13, 16, true, 3, false); g->name = "rmat13"; gs.push_back(g); }
    { auto* g = new HostGraph; build_rmat(*g, 12, 8, false, 4, false); g->name = "rmat12dir"; gs.push_back(g); }
    { auto* g = new HostGraph; make_random(*g, 5000, 12000, 5); g->name = "random"; gs.push_back(g); }
    { auto* g = new HostGraph; std::vector<RawEdge> el; std::mt19937_64 r(9);      // hubs + many degree-1 leaves
      int n = 20000; for (int v = 50; v < n; ++v) el.push_back({(vid_t)(r() % 50), (vid_t)v, 0});
      for (int i = 0; i < 400; ++i) el.push_back({(vid_t)(r() % 50), (vid_t)(r() % 50), 0});
      for (int i = 0; i < 3000; ++i) el.push_back({(vid_t)(50 + r() % (n - 50)), (vid_t)(50 + r() % (n - 50)), 0});
      build_csr(*g, n, el, true, false, 9, false); g->name = "leafy"; gs.push_back(g); }
    for (HostGraph* g : gs) {
        GraphStats st = graph_stats(*g);
        auto srcs = pick_sources(*g, 3, 7);
        ProbeScratch ps;
        for (int s : srcs) {
            std::vector<float> ref; dijkstra(*g, s, ref);
            Topology tp = topology_probe(*g, s, ps);
            struct Cfg { const char* name; Tunables T; };
            std::vector<Cfg> cfgs;
            { Cfg c{"auto", {}}; cfgs.push_back(c); }
            { Cfg c{"delta-adapt", {}}; c.T.mode = MODE_DELTA; cfgs.push_back(c); }
            { Cfg c{"delta-tiny", {}}; c.T.mode = MODE_DELTA; c.T.delta0 = 0.05f; c.T.adapt = 0; cfgs.push_back(c); }
            { Cfg c{"delta-huge", {}}; c.T.mode = MODE_DELTA; c.T.delta0 = 50.f; c.T.adapt = 0; cfgs.push_back(c); }
            { Cfg c{"p-mode", {}}; c.T.mode = MODE_P; c.T.p_target = 64; cfgs.push_back(c); }
            { Cfg c{"p-mode-big", {}}; c.T.mode = MODE_P; c.T.p_target = 4096; cfgs.push_back(c); }
            { Cfg c{"nodefer", {}}; c.T.defer = 0; cfgs.push_back(c); }
            { Cfg c{"nodefer-p", {}}; c.T.defer = 0; c.T.mode = MODE_P; c.T.p_target = 100; cfgs.push_back(c); }
            { Cfg c{"adapt-aggr", {}}; c.T.mode = MODE_DELTA; c.T.par_lo = 1000000; c.T.red_hi = 1.05f; cfgs.push_back(c); }
            { Cfg c{"noleaf", {}}; c.T.leaf = 0; cfgs.push_back(c); }
            { Cfg c{"leaf", {}}; c.T.leaf = 1; cfgs.push_back(c); }
            { Cfg c{"leaf-nodefer", {}}; c.T.leaf = 1; c.T.defer = 0; cfgs.push_back(c); }
            { Cfg c{"leaf-p", {}}; c.T.leaf = 1; c.T.mode = MODE_P; c.T.p_target = 64; cfgs.push_back(c); }
            { Cfg c{"host-t8", {}}; c.T.defer = 1; c.T.host_full = 8; cfgs.push_back(c); }          // mixed: short host lists whole, long split
            { Cfg c{"host-split", {}}; c.T.defer = 1; c.T.host_full = 0; cfgs.push_back(c); }
            { Cfg c{"host-whole", {}}; c.T.defer = 1; c.T.host_full = 1 << 30; cfgs.push_back(c); }
            // host-resident list sets (hybrid placements): none, the longest lists
            // (degree-aware), a random half, all (zero-copy)
            std::vector<std::pair<const char*, std::vector<uint8_t>>> hosts;
            hosts.push_back({"", {}});
            { std::vector<uint8_t> h(g->n, 0); std::vector<int64_t> d(g->n); for (int64_t v = 0; v < g->n; ++v) d[v] = g->deg(v);
              std::vector<int64_t> srt = d; std::sort(srt.begin(), srt.end()); int64_t th = srt[g->n * 3 / 4];
              for (int64_t v = 0; v < g->n; ++v) h[v] = d[v] > th; hosts.push_back({"+hostLong", h}); }
            { std::vector<uint8_t> h(g->n, 0); std::mt19937_64 r(77); for (int64_t v = 0; v < g->n; ++v) h[v] = r() & 1; hosts.push_back({"+hostHalf", h}); }
            hosts.push_back({"+hostAll", std::vector<uint8_t>(g->n, 1)});
            std::vector<Cfg> base = cfgs; cfgs.clear();
            std::vector<std::vector<uint8_t>> cfg_host;
            static std::vector<std::string> names; names.reserve(100000);
            for (auto& hs : hosts) for (auto& cf : base) {
                if (hs.first[0] && !(std::string(cf.name) == "auto" || std::string(cf.name) == "delta-tiny" || std::string(cf.name) == "p-mode"
                                     || std::string(cf.name) == "leaf" || std::string(cf.name) == "adapt-aggr"
                                     || std::string(cf.name).rfind("host-", 0) == 0)) continue;
                names.push_back(std::string(cf.name) + hs.first);
                Cfg c2 = cf; c2.name = names.back().c_str(); cfgs.push_back(c2); cfg_host.push_back(hs.second);
            }
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                auto& cf = cfgs[ci];
                Params p = make_params(tp, g->n, cf.T);
                for (int rep = 0; rep < 3; ++rep) {
                    Sim sim(*g, 1000 + rep); Ctrl c; sim.host = cfg_host[ci];
                    sim.solve(s, p, c);
                    int64_t mm = compare_dist(sim.dist, ref);
                    CertResult cr = certify(*g, s, sim.dist);
                    ++tests;
                    if (mm || !cr.ok) { ++fails; printf("FAIL %s src=%d cfg=%s rep=%d mismatches=%lld cert=%lld\n", g->name.c_str(), s, cf.name, rep, (long long)mm, (long long)cr.violations); }
                    else if (rep == 0) printf("ok   %-10s src=%-6d %-11s class=%s passes=%-6d relaxP=%-5d buckets=%-5d relax=%lld delta %.3g->%.3g\n",
                                              g->name.c_str(), s, cf.name, tp.cls(), c.total_passes, c.relax_passes, c.buckets, sim.relax, p.delta0, c.delta);
                }
            }
        }
    }
    printf("\n%d / %d tests passed\n", tests - fails, tests);
    return fails ? 1 : 0;
}
