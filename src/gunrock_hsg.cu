// =============================================================================
// Gunrock (essentials v2.0.0) SSSP driver that reads hetero_sssp's graphs
// directly (.hsg cache, SNAP .txt, DIMACS .gr or rmat:S:EF) instead of a text
// Matrix-Market file. Everything after loading is identical to Gunrock's own
// examples/algorithms/sssp/sssp.cu: format::csr_t on the device ->
// graph::build -> gunrock::sssp::run(G, src, dist, pred), whose return value
// is Gunrock's own enact() timer (problem init/reset excluded).
//
// Same graph, weights and sources as hetero_sssp; every result is checked with
// the same exact certificate; rows are appended in the same CSV schema.
// Built inside Gunrock's CMake (scripts/setup_gunrock.sh) as target sssp_hsg.
// =============================================================================
#include <gunrock/algorithms/sssp.hxx>
#include "graph.hpp"
#include "cpu_ref.hpp"
#include <climits>
#include <sstream>

static std::vector<std::string> split_s(const std::string& s, char c) {
    std::vector<std::string> r; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, c)) if (!x.empty()) r.push_back(x);
    return r;
}
static double median_d(std::vector<double> v) {
    std::sort(v.begin(), v.end()); size_t k = v.size();
    return k == 0 ? 0 : (k % 2 ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]));
}

int main(int argc, char** argv) {
    std::string gpath, csvp, tag = "incore", srcin; int nsrc = 4, runs = 3, warm = 1; uint64_t seed = 42;
    bool verify = true; std::string cache_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "--graph") gpath = nx();
        else if (a == "--csv") csvp = nx();
        else if (a == "--tag") tag = nx();
        else if (a == "--sources") nsrc = atoi(nx().c_str());
        else if (a == "--sources-in") srcin = nx();
        else if (a == "--runs") runs = atoi(nx().c_str());
        else if (a == "--warmup") warm = atoi(nx().c_str());
        else if (a == "--seed") seed = strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--cache-dir") cache_dir = nx();
        else if (a == "--no-verify") verify = false;
        else { fprintf(stderr, "usage: sssp_hsg --graph G [--sources K|--sources-in f] [--runs R] [--warmup W] [--csv f] [--tag t]\n"); return 1; }
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);

    // ---------------- load (same loaders/weights as hetero_sssp) ----------------
    HostGraph g; std::string gname;
    if (gpath.rfind("rmat:", 0) == 0) {
        auto f = split_s(gpath, ':'); int sc = atoi(f[1].c_str()), ef = f.size() > 2 ? atoi(f[2].c_str()) : 16;
        bool sym = !(f.size() > 3 && f[3] == "dir");
        gname = "rmat" + std::to_string(sc) + "_ef" + std::to_string(ef) + (sym ? "" : "_dir");
        std::string cp = cache_dir.empty() ? "" : cache_dir + "/" + gname + ".hsg";
        if (!cp.empty() && file_exists(cp) && load_hsg(g, cp, false)) {} else build_rmat(g, sc, ef, sym, seed, false);
    } else {
        gname = base_name(gpath);
        std::string cp = cache_dir.empty() ? "" : cache_dir + "/" + gname + ".hsg";
        bool ok = false;
        if (ends_with(gpath, ".hsg")) ok = load_hsg(g, gpath, false);
        else if (!cp.empty() && file_exists(cp)) ok = load_hsg(g, cp, false);
        if (!ok) ok = ends_with(gpath, ".gr") ? load_dimacs(g, gpath, seed, false, false)
                    : ends_with(gpath, ".hsg") ? false : load_snap(g, gpath, seed, false);
        if (!ok) { fprintf(stderr, "cannot load %s\n", gpath.c_str()); return 1; }
    }
    GraphStats st = graph_stats(g);
    printf("[gunrock] graph %s: n=%lld m=%lld\n", gname.c_str(), (long long)g.n, (long long)g.m);

    std::vector<vid_t> sources;
    if (!srcin.empty()) { FILE* f = fopen(srcin.c_str(), "r"); int x; while (f && fscanf(f, "%d", &x) == 1) sources.push_back(x); if (f) fclose(f); }
    if (sources.empty()) sources = pick_sources(g, nsrc, seed);
    if ((int)sources.size() > nsrc) sources.resize(nsrc);

    FILE* csv = nullptr;
    if (!csvp.empty()) {
        bool fresh = !file_exists(csvp);
        csv = fopen(csvp.c_str(), "a");
        if (csv && fresh) fprintf(csv, "tag,graph,n,m,class,method,mem,src,runs,ms_median,ms_min,ms_mean,probe_ms,passes,relax_passes,buckets,"
                                       "persist_passes,wide_passes,persist_launches,edges_relaxed,updates,reached,verified,mteps,param,final_delta,"
                                       "mode,dev_edge_frac,note\n");
    }
    auto fail_rows = [&](std::string why) {
        std::replace(why.begin(), why.end(), ',', ';');
        printf("[gunrock] %s: %s\n", gname.c_str(), why.c_str());
        for (vid_t s : sources) if (csv) fprintf(csv, "%s,%s,%lld,%lld,,Gunrock,device,%d,0,,,,,,,,,,,,,,,,,,,,%s\n", tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m, s, why.c_str());
        if (csv) fclose(csv);
    };
    if (g.m > INT_MAX || g.n > INT_MAX) { fail_rows("int32-edge-limit (Gunrock uses int edge ids)"); return 0; }

    using namespace gunrock;
    using namespace memory;
    using vertex_t = int; using edge_t = int; using weight_t = float;
    using csr_t = format::csr_t<memory_space_t::device, vertex_t, edge_t, weight_t>;
    try {
        const int n = (int)g.n; const int m = (int)g.m;
        csr_t csr(n, n, m);
        {
            std::vector<int> ro(n + 1), ci(m); std::vector<float> wv(m);
            for (int i = 0; i <= n; ++i) ro[i] = (int)g.row[i];
            for (int e = 0; e < m; ++e) { ci[e] = g.adj[e].v; wv[e] = g.adj[e].w; }
            thrust::copy(ro.begin(), ro.end(), csr.row_offsets.begin());
            thrust::copy(ci.begin(), ci.end(), csr.column_indices.begin());
            thrust::copy(wv.begin(), wv.end(), csr.nonzero_values.begin());
        }
        graph::graph_properties_t props;          // same as a "general" .mtx in Gunrock's loader
        props.directed = true; props.symmetric = false; props.weighted = true;
        auto G = graph::build<memory_space_t::device>(props, csr);
        thrust::device_vector<weight_t> distances(n);
        thrust::device_vector<vertex_t> predecessors(n);

        for (vid_t s0 : sources) {
            std::vector<double> times;
            for (int r = 0; r < warm + runs; ++r) {
                vertex_t s = s0;
                float ms = gunrock::sssp::run(G, s, distances.data().get(), predecessors.data().get());
                if (r >= warm) times.push_back(ms);
            }
            cudaError_t ce = cudaDeviceSynchronize();
            if (ce != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ce));
            int verified = -1; int64_t reached = 0;
            std::vector<float> d(n);
            thrust::copy(distances.begin(), distances.end(), d.begin());
            if (verify) {
                CertResult cr = certify(g, s0, d); verified = cr.ok ? 1 : 0; reached = cr.reached;
                if (!cr.ok) printf("  !! Gunrock: certificate FAILED (%lld violations)\n", (long long)cr.violations);
            } else for (float x : d) reached += x < INF_F;
            double med = median_d(times), mn = *std::min_element(times.begin(), times.end()), mean = 0;
            for (double t : times) mean += t; mean /= times.size();
            printf("  %-24s src=%-9d %10.3f ms  (min %.3f)  reached=%lld %s\n", "Gunrock", s0, med, mn, (long long)reached,
                   verified == 1 ? "OK" : verified == 0 ? "WRONG" : "");
            if (csv) { fprintf(csv, "%s,%s,%lld,%lld,,Gunrock,device,%d,%d,%.4f,%.4f,%.4f,,,,,,,,,,%lld,%d,%.2f,,,,1.0,gunrock-v2.0.0\n",
                               tag.c_str(), gname.c_str(), (long long)g.n, (long long)g.m, s0, (int)times.size(), med, mn, mean,
                               (long long)reached, verified, g.m / med / 1000.0); fflush(csv); }
        }
    } catch (std::exception& e) {
        std::string w = e.what();
        fail_rows((w.find("out of memory") != std::string::npos || w.find("bad_alloc") != std::string::npos) ? std::string("OOM") : "ERR:" + w.substr(0, 60));
        return 0;
    }
    if (csv) fclose(csv);
    return 0;
}
