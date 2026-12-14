// Host-side test of the hybrid placement plan and list gather (no GPU needed).
// Build: nvcc -O2 -std=c++17 -Xcompiler -fopenmp -I../src hybrid_plan_test.cu -o hybrid_plan_test
#include "engine.cuh"
#include <random>

static int check(const HostGraph& g, bool prefix, long long cap_e, long long SB) {
    HybridPlan P = hybrid_plan(g, prefix, cap_e);
    const int64_t n = g.n; const long long dev_e = P.pre[n];
    int bad = 0;
    if (dev_e > cap_e) { printf("  over budget %lld > %lld\n", dev_e, cap_e); ++bad; }
    std::vector<Edge> dev((size_t)std::max<long long>(dev_e, 1));
    std::vector<uint8_t> written((size_t)std::max<long long>(dev_e, 1), 0);
    if (dev_e > 0)
        hybrid_gather(g, P, SB, [&](long long dst, const Edge* src, long long cnt) {
            for (long long i = 0; i < cnt; ++i) { dev[dst + i] = src[i]; written[dst + i]++; } });
    for (long long i = 0; i < dev_e; ++i) if (written[i] != 1) { ++bad; break; }
    // emulate adj_base(): every edge of every list must read back unchanged
    for (int64_t u = 0; u < n && bad < 5; ++u) {
        const Edge* A; long long off;
        if (P.pos[u] != NOT_DEV) { A = dev.data(); off = (long long)g.row[u] - (long long)P.pos[u]; }
        else { A = g.adj; off = 0; }
        for (long long e = g.row[u]; e < (long long)g.row[u + 1]; ++e)
            if (A[e - off].v != g.adj[e].v || A[e - off].w != g.adj[e].w) { printf("  mismatch u=%lld e=%lld\n", (long long)u, e); ++bad; break; }
    }
    long long maxsel = 0, minuns = LLONG_MAX, host_e = 0;
    for (int64_t u = 0; u < n; ++u) {
        long long d = g.row[u + 1] - g.row[u]; if (d == 0) continue;
        if (P.sel[u]) maxsel = std::max(maxsel, d); else { minuns = std::min(minuns, d); host_e += d; }
    }
    if (!prefix && (long long)g.m > cap_e) {
        if (maxsel > P.D + 1 || (minuns != LLONG_MAX && minuns < P.D + 1)) { printf("  not shortest-first: D=%lld maxsel=%lld minuns=%lld\n", P.D, maxsel, minuns); ++bad; }
        if (cap_e - dev_e > P.D + 1) { printf("  budget not filled: room %lld > D+1=%lld\n", cap_e - dev_e, P.D + 1); ++bad; }
    }
    printf("%s %-7s cap=%-9lld SB=%-7lld dev=%-9lld (%.1f%%) D=%-5lld host lists=%-7lld mean %.1f  host edges %lld\n", bad ? "FAIL" : "ok  ",
           prefix ? "prefix" : "degree", cap_e, SB, dev_e, 100.0 * dev_e / g.m, P.D, P.host_lists,
           P.host_lists ? (double)host_e / P.host_lists : 0.0, host_e);
    return bad;
}

int main() {
    HostGraph g; build_rmat(g, 16, 16, true, 11, false);
    int bad = 0;
    for (double f : {0.0, 0.01, 0.3, 0.52, 0.9, 1.0, 1.5})
        for (bool prefix : {false, true})
            for (long long SB : {1LL << 27, 1000LL, 7LL})
                bad += check(g, prefix, (long long)(f * g.m), SB);
    printf("\n%s\n", bad ? "FAILED" : "all hybrid plan tests passed");
    return bad ? 1 : 0;
}
