// =============================================================================
// Hetero-SSSP v4 -- benchmark driver
//
//   hetero_sssp --graph <file|rmat:S:EF[:sym|dir]> [options]
//
// Runs Hetero-SSSP, its ablations and in-harness baselines on the same graph,
// sources, weights and timer; verifies every result with an exact parallel
// certificate; appends one CSV row per (method, source).
// =============================================================================
#include "baselines.cuh"
#include "cpu_ref.hpp"
#include "probe.hpp"
#include "ooc_common.hpp"
#include <map>
#include <sstream>

enum MKind { MK_HETERO, MK_BF, MK_NEARFAR, MK_DSTAR, MK_PSTEP, MK_DIJKSTRA };
struct Method { std::string name; MKind kind; Tunables T; float scale = 1.f; bool absolute = false; };

struct Opts {
    std::string graph, csv, trace, export_mtx, export_sources, sources_in, cache_dir, tag;
    std::vector<std::string> methods = {"hetero", "bf", "nearfar", "dstar", "pstep", "dijkstra"};
    std::vector<int> mems = {MEM_DEVICE};
    // fixed-parameter baselines are run over a grid; the summary reports the best value per graph
    // Fixed-parameter baselines use ONE common setting for every graph (no per-graph tuning):
    // Delta in {1, 2} (absolute, weights are in [0.1, 1)) and p in {2^16, 2^20}.
    // --base-scales k1,k2 switches to a grid relative to the mean edge weight (sensitivity study).
    std::vector<float> base_deltas = {1.f, 2.f};
    std::vector<float> base_scales;                                   // Delta = k * mean edge weight (empty: off)
    std::vector<float> p_values = {65536, 1048576};
    float wscale = 0.f;                                               // >0: weights -> round(w * wscale)
    std::vector<int> srcs;
    int nsources = 4, runs = 3, warmup = 1; uint64_t seed = 42; bool orig_w = false, info = false;
    bool dijkstra_all = false, verify = true, no_run = false;
    double dev_budget_gb = -1, max_run_s = 120; int persist_bpsm = 2; Tunables T;
};

static std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> r; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, c)) if (!x.empty()) r.push_back(x);
    return r;
}

static void usage() {
    printf(
"hetero_sssp --graph G [options]\n"
"  G: SNAP edge list (.txt), DIMACS (.gr), cached binary (.hsg), or rmat:SCALE:EF[:sym|dir]\n"
"  --methods a,b,..     hetero,hetero-nopersist,hetero-nowide,hetero-nodefer,hetero-notier,hetero-noleaf,hetero-leaf,hetero-defer,\n"
"                       hetero-fixed,hetero-delta,hetero-p,hetero-hostdefer,hetero-hostfull,bf,nearfar,dstar,pstep,dijkstra\n"
"  --mem m1,m2          device|zerocopy|uvm|hybrid|hybrid-prefix  (default device)\n"
"  --dev-budget-gb X    hybrid: GB of adjacency kept on the GPU (default: all free memory - 1GB)\n"
"  --sources K | --src a,b,c | --sources-in file   (default 4 random sources, --seed)\n"
"  --runs R --warmup W  timed runs (median reported) / warm-up runs per (method,source)\n"
"  --max-run-s S        stop repeating a method once one run exceeds S seconds (default 120)\n"
"  --csv file           append results       --trace file   per-pass trace (hetero, first source)\n"
"  --cache-dir d        save/load binary graph cache      --orig-weights (DIMACS weights)\n"
"  --export-mtx f       write Matrix Market for Gunrock   --export-sources f\n"
"  --base-deltas a,b    fixed Delta values for nearfar/dstar (default 1,2; same for every graph)\n"
"  --base-scales a,b    instead: Delta grid in units of the mean edge weight (sensitivity study)\n"
"  --wscale S           quantise weights to round(w*S) (integer-weight comparisons)\n"
"  --p-values a,b       fixed p values for pstep (default 65536,1048576)\n"
"  --info               graph statistics + probe only     --no-verify    --dijkstra-all  --tag s\n"
"  tuning: --delta0 x --delta-k x --mode delta|p --p N --par-lo N --red-hi x --wide-on N --wide-off N\n"
"          --warp-t N --block-t N --huge-t N --persist-bpsm N (persistent blocks/SM)\n"
"          --no-adapt --no-persist --no-wide --no-defer --no-tiers --no-leaf\n");
}

static bool parse(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--graph") o.graph = nx();
        else if (a == "--methods") o.methods = split(nx(), ',');
        else if (a == "--mem") { o.mems.clear(); for (auto& m : split(nx(), ',')) o.mems.push_back(m == "zerocopy" ? MEM_ZEROCOPY : m == "uvm" ? MEM_UVM : m == "hybrid" ? MEM_HYBRID : m == "hybrid-prefix" ? MEM_HYBRID_PREFIX : MEM_DEVICE); }
        else if (a == "--dev-budget-gb") o.dev_budget_gb = atof(nx().c_str());
        else if (a == "--sources") o.nsources = atoi(nx().c_str());
        else if (a == "--src") { for (auto& s : split(nx(), ',')) o.srcs.push_back(atoi(s.c_str())); }
        else if (a == "--sources-in") o.sources_in = nx();
        else if (a == "--runs") o.runs = atoi(nx().c_str());
        else if (a == "--warmup") o.warmup = atoi(nx().c_str());
        else if (a == "--seed") o.seed = strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--csv") o.csv = nx();
        else if (a == "--trace") o.trace = nx();
        else if (a == "--cache-dir") o.cache_dir = nx();
        else if (a == "--export-mtx") o.export_mtx = nx();
        else if (a == "--export-sources") o.export_sources = nx();
        else if (a == "--orig-weights") o.orig_w = true;
        else if (a == "--info") o.info = true;
        else if (a == "--no-run") o.no_run = true;
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--dijkstra-all") o.dijkstra_all = true;
        else if (a == "--tag") o.tag = nx();
        else if (a == "--base-scales") { o.base_scales.clear(); o.base_deltas.clear(); for (auto& s : split(nx(), ',')) o.base_scales.push_back((float)atof(s.c_str())); }
        else if (a == "--base-deltas") { o.base_deltas.clear(); for (auto& s : split(nx(), ',')) o.base_deltas.push_back((float)atof(s.c_str())); }
        else if (a == "--wscale") o.wscale = (float)atof(nx().c_str());
        else if (a == "--p-values") { o.p_values.clear(); for (auto& s : split(nx(), ',')) o.p_values.push_back((float)atof(s.c_str())); }
        else if (a == "--delta0") o.T.delta0 = (float)atof(nx().c_str());
        else if (a == "--delta-k") o.T.delta_k = (float)atof(nx().c_str());
        else if (a == "--mode") o.T.mode = (nx() == "p") ? MODE_P : MODE_DELTA;
        else if (a == "--p") o.T.p_target = atoi(nx().c_str());
        else if (a == "--par-lo") o.T.par_lo = atoi(nx().c_str());
        else if (a == "--red-hi") o.T.red_hi = (float)atof(nx().c_str());
        else if (a == "--grow") o.T.grow = (float)atof(nx().c_str());
        else if (a == "--shrink") o.T.shrink = (float)atof(nx().c_str());
        else if (a == "--wide-on") o.T.wide_on = atoi(nx().c_str());
        else if (a == "--wide-off") o.T.wide_off = atoi(nx().c_str());
        else if (a == "--warp-t") o.T.warp_t = atoi(nx().c_str());
        else if (a == "--block-t") o.T.block_t = atoi(nx().c_str());
        else if (a == "--huge-t") o.T.huge_t = atoi(nx().c_str());
        else if (a == "--persist-bpsm") o.persist_bpsm = atoi(nx().c_str());
        else if (a == "--max-run-s") o.max_run_s = atof(nx().c_str());
        else if (a == "--no-adapt") o.T.adapt = 0;
        else if (a == "--no-persist") o.T.persist = 0;
        else if (a == "--no-wide") o.T.wide = 0;
        else if (a == "--no-defer") o.T.defer = 0;
        else if (a == "--no-tiers") o.T.tiers = 0;
        else if (a == "--no-leaf") o.T.leaf = 0;
        else if (a == "-h" || a == "--help") { usage(); exit(0); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return false; }
    }
    return !o.graph.empty();
}

static void merge_T(Tunables& dst, const Tunables& src) {   // src overrides dst where set
#define MG(f) if (src.f >= 0) dst.f = src.f;
    MG(delta0) MG(delta_k) MG(red_hi) MG(grow) MG(shrink) MG(mode) MG(p_target) MG(par_lo) MG(wide_on) MG(wide_off)
    MG(warp_t) MG(block_t) MG(huge_t) MG(adapt) MG(persist) MG(wide) MG(defer) MG(tiers) MG(leaf) MG(host_full)
#undef MG
}

static std::vector<Method> build_methods(const Opts& o) {
    std::vector<Method> ms;
    char buf[64];
    for (auto& name : o.methods) {
        Method m; m.name = name; m.kind = MK_HETERO;
        if (name == "hetero") m.name = "Hetero-SSSP";
        else if (name == "hetero-nopersist") { m.name = "Hetero-noPersist"; m.T.persist = 0; }
        else if (name == "hetero-nowide")    { m.name = "Hetero-noWide";    m.T.wide = 0; }
        else if (name == "hetero-nodefer")   { m.name = "Hetero-noDefer";   m.T.defer = 0; }
        else if (name == "hetero-notier")    { m.name = "Hetero-noTier";    m.T.tiers = 0; }
        else if (name == "hetero-noleaf")    { m.name = "Hetero-noLeaf";    m.T.leaf = 0; }
        else if (name == "hetero-leaf")      { m.name = "Hetero-forceLeaf"; m.T.leaf = 1; }
        else if (name == "hetero-defer")     { m.name = "Hetero-forceDefer"; m.T.defer = 1; }
        else if (name == "hetero-hostdefer") { m.name = "Hetero-hostSplit"; m.T.host_full = 0; }
        else if (name == "hetero-hostfull")  { m.name = "Hetero-hostWhole"; m.T.host_full = INT_MAX; }
        else if (name == "hetero-fixed")     { m.name = "Hetero-fixedDelta"; m.T.adapt = 0; m.T.mode = MODE_DELTA; }
        else if (name == "hetero-delta")     { m.name = "Hetero-DeltaMode"; m.T.mode = MODE_DELTA; }
        else if (name == "hetero-p")         { m.name = "Hetero-PMode";     m.T.mode = MODE_P; }
        else if (name == "bf")       { m.name = "GPU-BF"; m.kind = MK_BF; }
        else if (name == "dijkstra") { m.name = "Dijkstra-CPU"; m.kind = MK_DIJKSTRA; }
        else if (name == "nearfar" || name == "dstar" || name == "pstep") {
            const MKind kd = name == "nearfar" ? MK_NEARFAR : name == "dstar" ? MK_DSTAR : MK_PSTEP;
            const char* fam = name == "nearfar" ? "NearFar-Delta" : "DeltaStar";
            if (kd == MK_PSTEP) {
                for (float s : o.p_values) { Method b; b.kind = kd; b.scale = s; snprintf(buf, sizeof(buf), "PStep(p=%d)", (int)s); b.name = buf; ms.push_back(b); }
            } else {
                for (float s : o.base_deltas) { Method b; b.kind = kd; b.scale = s; b.absolute = true; snprintf(buf, sizeof(buf), "%s(D=%g)", fam, s); b.name = buf; ms.push_back(b); }
                for (float s : o.base_scales) { Method b; b.kind = kd; b.scale = s; snprintf(buf, sizeof(buf), "%s(%gw)", fam, s); b.name = buf; ms.push_back(b); }
            }
            continue;
        } else { fprintf(stderr, "unknown method %s (ignored)\n", name.c_str()); continue; }
        ms.push_back(m);
    }
    return ms;
}

static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); size_t k = v.size(); return k % 2 ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]); }

static FILE* open_csv(const std::string& path) {
    if (path.empty()) return nullptr;
    bool fresh = !file_exists(path);
    FILE* f = fopen(path.c_str(), "a");
    if (f && fresh)
        fprintf(f, "tag,graph,n,m,class,method,mem,src,runs,ms_median,ms_min,ms_mean,probe_ms,passes,relax_passes,buckets,"
                   "persist_passes,wide_passes,persist_launches,edges_relaxed,updates,reached,verified,mteps,param,final_delta,"
                   "mode,dev_edge_frac,note\n");
    return f;
}

int main(int argc, char** argv) {
    Opts o;
    if (!parse(argc, argv, o)) { usage(); return 1; }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool gpu_needed = !(o.no_run || o.info);
    if (gpu_needed) {
        int dev = 0; cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        size_t fm, tm; CUDA_CHECK(cudaMemGetInfo(&fm, &tm));
        printf("GPU: %s  SMs=%d  CC=%d.%d  mem=%.1f GB (free %.1f)  host threads=%d\n", prop.name, prop.multiProcessorCount,
               prop.major, prop.minor, tm / 1e9, fm / 1e9, omp_get_max_threads());
    } else printf("host threads=%d (no GPU work in this mode)\n", omp_get_max_threads());

    // ------------------------------------------------------------ load graph
    bool need_pinned = false;
    for (int m : o.mems) if (m == MEM_ZEROCOPY || is_hybrid_mode(m)) need_pinned = gpu_needed;
    HostGraph g; WallTimer lt;
    std::string gname;
    if (o.graph.rfind("rmat:", 0) == 0) {
        auto f = split(o.graph, ':');
        int scale = atoi(f[1].c_str()), ef = f.size() > 2 ? atoi(f[2].c_str()) : 16;
        bool sym = !(f.size() > 3 && f[3] == "dir");
        gname = "rmat" + std::to_string(scale) + "_ef" + std::to_string(ef) + (sym ? "" : "_dir");
        std::string cpath = o.cache_dir.empty() ? "" : o.cache_dir + "/" + gname + ".hsg";
        if (!(!cpath.empty() && file_exists(cpath) && load_hsg(g, cpath, need_pinned))) {
            build_rmat(g, scale, ef, sym, o.seed, need_pinned); if (!cpath.empty()) save_hsg(g, cpath); }
    } else if (ends_with(o.graph, ".hsg")) {
        gname = base_name(o.graph);
        if (!load_hsg(g, o.graph, need_pinned)) { fprintf(stderr, "failed to load %s\n", o.graph.c_str()); return 1; }
    } else {
        gname = base_name(o.graph);
        std::string cpath = o.cache_dir.empty() ? "" : o.cache_dir + "/" + gname + ".hsg";
        if (!(!cpath.empty() && file_exists(cpath) && load_hsg(g, cpath, need_pinned))) {
            bool okl = ends_with(o.graph, ".gr") ? load_dimacs(g, o.graph, o.seed, o.orig_w, need_pinned)
                                                 : load_snap(g, o.graph, o.seed, need_pinned);
            if (!okl) return 1;
            if (!cpath.empty()) save_hsg(g, cpath);
        }
    }
    g.name = gname;
    if (o.wscale > 0) {   // integer weights, for comparisons with systems that only accept them (Subway, HyTGraph)
        quantize_weights(g, o.wscale);
        printf("weights quantised to round(w * %g)\n", o.wscale);
    }
    WallTimer stt; GraphStats st = graph_stats(g); double stats_ms = stt.ms();
    printf("Graph %s: n=%lld m=%lld (directed edges) avg_deg=%.2f max_deg=%lld isolated=%lld w=[%.3f..%.3f] mean %.3f  load %.0f ms, stats %.1f ms\n",
           gname.c_str(), (long long)g.n, (long long)g.m, st.avg_deg, (long long)st.max_deg, (long long)st.isolated,
           st.w_min, st.w_max, st.w_mean, lt.ms(), stats_ms);

    // ------------------------------------------------------------ sources
    std::vector<vid_t> sources;
    if (!o.srcs.empty()) sources.assign(o.srcs.begin(), o.srcs.end());
    else if (!o.sources_in.empty()) {
        FILE* f = fopen(o.sources_in.c_str(), "r"); int x;
        while (f && fscanf(f, "%d", &x) == 1) sources.push_back(x);
        if (f) fclose(f);
        if ((int)sources.size() > o.nsources) sources.resize(o.nsources);
    } else sources = pick_sources(g, o.nsources, o.seed);
    if (sources.empty()) { fprintf(stderr, "no valid source\n"); return 1; }
    printf("Sources:"); for (vid_t s : sources) printf(" %d", s); printf("\n");
    if (!o.export_sources.empty()) {
        FILE* f = fopen(o.export_sources.c_str(), "w");
        for (vid_t s : sources) fprintf(f, "%d\n", s);
        fclose(f);
    }
    if (!o.export_mtx.empty()) {
        if (file_exists(o.export_mtx)) printf("[mtx] %s exists, skipping export\n", o.export_mtx.c_str());
        else export_mtx(g, o.export_mtx);
    }

    ProbeScratch ps;
    if (o.info) {
        for (vid_t s : sources) {
            Topology tp = topology_probe(g, s, ps);
            Params p = make_params(tp, g.n, o.T);
            printf("  src %d: class=%s depth=%d growth=%.2f leaves=%.2f probe_reached=%lld probe=%.3f ms -> mode=%s delta0=%.4f leafprune=%d\n",
                   s, tp.cls(), tp.depth, tp.growth, tp.leaf_frac, (long long)tp.probe_reached, tp.ms, p.mode == MODE_P ? "p" : "delta", p.delta0, p.prune_leaves);
        }
    }
    if (o.no_run || o.info) return 0;

    // ------------------------------------------------------------ device setup
    std::vector<Method> methods = build_methods(o);
    bool any_gpu_hetero = false, any_base = false;
    for (auto& m : methods) { if (m.kind == MK_HETERO) any_gpu_hetero = true; else if (m.kind != MK_DIJKSTRA) any_base = true; }
    FILE* csv = open_csv(o.csv);

    HeteroEngine eng; BaseState bs; eng.persist_bpsm = o.persist_bpsm;
    if (any_gpu_hetero && !eng.init({(int)g.n, (long long)g.m})) { fprintf(stderr, "engine state allocation failed (%s)\n", eng.err.c_str()); }
    if (any_base && !bs.init((int)g.n)) { fprintf(stderr, "baseline state allocation failed\n"); }
    printf("Persistent executor: %s (%d of max %d blocks/SM x %d SMs x %d threads)\n", eng.coop_ok ? "available" : "UNAVAILABLE",
           std::min(eng.per_sm_max, o.persist_bpsm), eng.per_sm_max, eng.num_sms, BLK);

    std::vector<float> dref; vid_t dij_src = -1;
    std::map<std::string, std::vector<double>> summary;
    const bool incore_only = (o.mems.size() == 1 && o.mems[0] == MEM_DEVICE);
    double presort_ms = (any_gpu_hetero && incore_only) ? measure_presort(g) : -1;
    if (presort_ms >= 0) printf("One-time preprocessing (weight-sorted adjacency, %d CPU threads): %.1f ms\n", omp_get_max_threads(), presort_ms);

    for (int mem : o.mems) {
        DeviceGraphStore store;
        size_t freeb, totb; cudaMemGetInfo(&freeb, &totb);
        // the store allocates row offsets (8 B/vertex), the leaf flags (1 B) and, for hybrid,
        // the list positions (4 B) next to the adjacency: keep 1 GB free for the runtime
        double budget = o.dev_budget_gb > 0 ? o.dev_budget_gb
                      : std::max(0.0, freeb / 1e9 - 1.0 - (g.n + 1) * 8.0 / 1e9 - g.n * (is_hybrid_mode(mem) ? 5.0 : 1.0) / 1e9);
        bool stored = store.build(g, mem, budget);
        if (!stored) printf("[mem=%s] graph store failed: %s\n", mem_name(mem), store.err.c_str());
        const DevGraph& dg = store.g;

        for (size_t si = 0; si < sources.size(); ++si) {
            vid_t src = sources[si];
            Topology tp = topology_probe(g, src, ps);
            const bool has_huge = tp.social;
            Params base_p = make_params(tp, g.n, o.T);
            printf("\n=== %s  mem=%s  src=%d  class=%s depth=%d growth=%.2f leaves=%.2f probe=%.3f ms  mode=%s delta0=%.4f par_lo=%d red_hi=%.1f leafprune=%d\n",
                   gname.c_str(), mem_name(mem), src, tp.cls(), tp.depth, tp.growth, tp.leaf_frac, tp.ms,
                   base_p.mode == MODE_P ? "p" : "delta", base_p.delta0, base_p.par_lo, base_p.red_hi, base_p.prune_leaves);
            std::vector<float> dist;
            for (auto& m : methods) {
                if (m.kind == MK_DIJKSTRA) {
                    if (mem != o.mems[0]) continue;
                    if (!(si == 0 || o.dijkstra_all)) continue;
                    double ms = dijkstra(g, src, dref); dij_src = src;
                    int64_t reached = 0; for (float d : dref) reached += d < INF_F;
                    printf("  %-24s %10.2f ms  reached=%lld\n", m.name.c_str(), ms, (long long)reached);
                    summary[m.name].push_back(ms);
                    if (csv) fprintf(csv, "%s,%s,%lld,%lld,%s,%s,cpu,%d,1,%.4f,%.4f,%.4f,%.4f,0,0,0,0,0,0,0,0,%lld,1,%.2f,,,,,\n",
                                     o.tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m, tp.cls(), m.name.c_str(), src, ms, ms, ms,
                                     tp.ms, (long long)reached, g.m / ms / 1000.0);
                    continue;
                }
                if (!stored || (m.kind == MK_HETERO && !eng.ok) || (m.kind != MK_HETERO && !bs.ok)) {
                    const char* why = !stored ? store.err.c_str() : "OOM(state)";
                    printf("  %-24s %10s\n", m.name.c_str(), why);
                    if (csv) fprintf(csv, "%s,%s,%lld,%lld,%s,%s,%s,%d,0,,,,,,,,,,,,,,,,,,,,%s\n", o.tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m,
                                     tp.cls(), m.name.c_str(), mem_name(mem), src, why);
                    continue;
                }
                Params p = base_p;
                if (m.kind == MK_HETERO) { Tunables T = o.T; merge_T(T, m.T); p = make_params(tp, g.n, T); }
                std::vector<double> times, warm; RunStats rs; BaseStats bst; bool okrun = true; std::string err;
                float param = 0;
                bool want_trace = (!o.trace.empty() && m.kind == MK_HETERO && m.name == "Hetero-SSSP" && si == 0);
                for (int r = 0; r < o.warmup + o.runs; ++r) {
                    double ms = 0;
                    switch (m.kind) {
                    case MK_HETERO: eng.want_trace = want_trace && r == o.warmup + o.runs - 1;
                                    rs = eng.run(dg, src, p, has_huge); ms = rs.ms; okrun = rs.ok; err = rs.err; param = p.mode == MODE_P ? p.p_target : p.delta0; break;
                    case MK_BF:      bst = run_bf(dg, bs, src); ms = bst.ms; okrun = bst.ok; err = bst.err; break;
                    case MK_NEARFAR: param = m.absolute ? m.scale : (float)st.w_mean * m.scale; bst = run_nearfar(dg, bs, src, param); ms = bst.ms; okrun = bst.ok; err = bst.err; break;
                    case MK_DSTAR:   param = m.absolute ? m.scale : (float)st.w_mean * m.scale; bst = run_sliding(dg, bs, src, false, param, 0); ms = bst.ms; okrun = bst.ok; err = bst.err; break;
                    case MK_PSTEP:   param = std::max(1.f, m.scale); bst = run_sliding(dg, bs, src, true, 0.f, (int)param); ms = bst.ms; okrun = bst.ok; err = bst.err; break;
                    default: break;
                    }
                    if (!okrun) break;
                    if (r >= o.warmup) times.push_back(ms); else warm.push_back(ms);
                    if (ms > o.max_run_s * 1000.0) { printf("  (%s: run took %.1f s > --max-run-s, not repeating)\n", m.name.c_str(), ms / 1000.0); break; }
                }
                if (okrun && times.empty()) times = warm;
                if (!okrun) {
                    printf("  %-24s FAILED: %s\n", m.name.c_str(), err.c_str());
                    if (csv) fprintf(csv, "%s,%s,%lld,%lld,%s,%s,%s,%d,0,,,,,,,,,,,,,,,,,,,,ERR:%s\n", o.tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m,
                                     tp.cls(), m.name.c_str(), mem_name(mem), src, err.c_str());
                    continue;
                }
                if (m.kind == MK_HETERO) eng.get_dist(dist);
                else { dist.resize(g.n); CUDA_CHECK(cudaMemcpy(dist.data(), bs.dist, (size_t)g.n * 4, cudaMemcpyDeviceToHost)); }
                int verified = -1; int64_t reached = 0;
                if (o.verify) {
                    CertResult cr = certify(g, src, dist); verified = cr.ok ? 1 : 0; reached = cr.reached;
                    if (!cr.ok) printf("  !! %s: certificate FAILED (%lld violations)\n", m.name.c_str(), (long long)cr.violations);
                    if (dij_src == src && !dref.empty()) {
                        int64_t mm = compare_dist(dist, dref);
                        if (mm) { printf("  !! %s: %lld mismatches vs Dijkstra\n", m.name.c_str(), (long long)mm); verified = 0; }
                    }
                } else { for (float d : dist) reached += d < INF_F; }
                double solve_med = median(times);
                if (m.kind == MK_HETERO) for (double& t : times) t += tp.ms;   // Hetero time = probe + solve
                double med = median(times), mn = *std::min_element(times.begin(), times.end());
                double mean = 0; for (double t : times) mean += t; mean /= times.size();
                summary[m.name + "|" + mem_name(mem)].push_back(med);
                if (m.kind == MK_HETERO) {
                    printf("  %-24s %10.3f ms  (solve %.3f + probe %.3f, min %.3f) passes=%d relax=%d buckets=%d persist=%d/%d launches=%d edges=%.2fM upd=%.2fM %s=%.4g->%.4g %s\n",
                           m.name.c_str(), med, solve_med, tp.ms, mn, rs.passes, rs.relax_passes, rs.buckets, rs.persist_passes, rs.passes, rs.persist_launches,
                           rs.relax / 1e6, rs.upd / 1e6, p.mode == MODE_P ? "p" : "delta", param, rs.final_delta,
                           verified == 1 ? "OK" : verified == 0 ? "WRONG" : "");
                    char note[96]; snprintf(note, sizeof(note), "solve_ms=%.4f;presort_ms=%.1f", solve_med, presort_ms);
                    if (csv) fprintf(csv, "%s,%s,%lld,%lld,%s,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d,%llu,%llu,%lld,%d,%.2f,%.6g,%.6g,%s,%.4f,%s\n",
                                     o.tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m, tp.cls(), m.name.c_str(), mem_name(mem), src, (int)times.size(),
                                     med, mn, mean, tp.ms, rs.passes, rs.relax_passes, rs.buckets, rs.persist_passes, rs.wide_passes, rs.persist_launches,
                                     rs.relax, rs.upd, (long long)reached, verified, g.m / med / 1000.0, param, rs.final_delta,
                                     p.mode == MODE_P ? "p" : "delta", store.dev_edge_fraction, note);
                    if (want_trace && !eng.trace.empty()) {
                        FILE* tf = fopen(o.trace.c_str(), "w");
                        if (tf) {
                            fprintf(tf, "pass,type,nq,np,ns,exec,hi,delta\n");
                            for (auto& t : eng.trace) fprintf(tf, "%d,%d,%d,%d,%d,%s,%.6g,%.6g\n", t.pass, t.type, t.nq, t.np, t.ns, t.exec ? "persist" : "wide", t.hi, t.delta);
                            fclose(tf); printf("  [trace] %zu passes -> %s\n", eng.trace.size(), o.trace.c_str());
                        }
                    }
                } else {
                    printf("  %-24s %10.3f ms  (min %.3f) steps=%d edges=%.2fM %s\n", m.name.c_str(), med, mn, bst.steps, bst.relax / 1e6,
                           verified == 1 ? "OK" : verified == 0 ? "WRONG" : "");
                    if (csv) fprintf(csv, "%s,%s,%lld,%lld,%s,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%d,%d,0,0,%d,0,%llu,0,%lld,%d,%.2f,%.6g,,,%.4f,\n",
                                     o.tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m, tp.cls(), m.name.c_str(), mem_name(mem), src, (int)times.size(),
                                     med, mn, mean, tp.ms, bst.steps, bst.steps, bst.steps, bst.relax, (long long)reached, verified, g.m / med / 1000.0,
                                     param, store.dev_edge_fraction);
                }
                if (csv) fflush(csv);
            }
        }
    }
    // ------------------------------------------------------------ summary
    printf("\n==== SUMMARY %s (n=%lld, m=%lld): mean over %zu sources of the median time ====\n", gname.c_str(), (long long)g.n, (long long)g.m, sources.size());
    double het = -1;
    for (auto& kv : summary) if (kv.first.rfind("Hetero-SSSP|", 0) == 0) { double s = 0; for (double v : kv.second) s += v; het = s / kv.second.size(); break; }
    for (auto& kv : summary) {
        double s = 0; for (double v : kv.second) s += v; s /= kv.second.size();
        printf("  %-34s %12.3f ms", kv.first.c_str(), s);
        if (het > 0) printf("   (Hetero-SSSP speedup %.2fx)", s / het);
        printf("\n");
    }
    if (csv) fclose(csv);
    return 0;
}
