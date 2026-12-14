// =============================================================================
// Subway (Sabet, Zhao, Gupta, EuroSys 2020) on hetero_sssp's graphs.
// Subway's own classes (Graph, Subgraph, SubgraphGenerator, Partitioner) and its
// sssp_async kernel are used unmodified (two bug fixes, see
// third_party/ooc/PATCHES.md); only Graph::ReadGraph() is replaced by an
// in-memory hand-over of the same graph, weights and sources hetero_sssp uses.
// The per-source flow below is Subway's sssp-async.cu main(), including its
// timed region ("Processing": from after the initial subgraph generation to
// convergence). The initial generation is timed separately and reported too.
// Subway uses 32-bit vertex/edge ids and unsigned integer weights.
// =============================================================================
#include "../third_party/ooc/Subway/shared/globals.hpp"
#include "../third_party/ooc/Subway/shared/graph.cuh"
#include "../third_party/ooc/Subway/shared/subgraph.cuh"
#include "../third_party/ooc/Subway/shared/partitioner.cuh"
#include "../third_party/ooc/Subway/shared/subgraph_generator.cuh"
#include "../third_party/ooc/Subway/shared/gpu_error_check.cuh"
#include "../third_party/ooc/Subway/shared/gpu_kernels.cuh"
#include "ext_api.hpp"
#include <chrono>
#include <climits>

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    std::string spec, csv, tag = "ooct", srcin, cache_dir; int nsrc = 1, runs = 3, warm = 1;
    float wscale = 1000.f; uint64_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "--graph") spec = nx();
        else if (a == "--csv") csv = nx();
        else if (a == "--tag") tag = nx();
        else if (a == "--sources") nsrc = atoi(nx().c_str());
        else if (a == "--sources-in") srcin = nx();
        else if (a == "--runs") runs = atoi(nx().c_str());
        else if (a == "--warmup") warm = atoi(nx().c_str());
        else if (a == "--wscale") wscale = (float)atof(nx().c_str());
        else if (a == "--seed") seed = strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--cache-dir") cache_dir = nx();
        else { fprintf(stderr, "usage: subway_hsg --graph G [--sources K|--sources-in f] [--runs R] [--wscale S] [--csv f]\n"); return 1; }
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    cudaFree(0);

    ExtCSR g;
    if (!ext_load(spec.c_str(), seed, wscale, srcin.c_str(), nsrc, cache_dir.c_str(), &g)) { fprintf(stderr, "cannot load %s\n", spec.c_str()); return 1; }
    const std::string gname = g.name; const std::vector<int64_t> sources = g.sources;
    const int64_t n64 = g.n, m64 = g.m;
    printf("[Subway] graph %s: n=%lld m=%lld  weights=round(w*%g)\n", gname.c_str(), (long long)n64, (long long)m64, wscale);
    if (m64 >= (int64_t)UINT_MAX || n64 >= (int64_t)UINT_MAX) {
        printf("[Subway] unsupported: 32-bit vertex/edge ids\n");
        for (int64_t s : sources) ext_csv_row(csv, tag, gname, n64, m64, "Subway", "hybrid", s, {}, -1, 0, "unsupported-32bit-ids");
        return 0;
    }

    // ---------------- Graph<OutEdgeWeighted>: the state ReadGraph() would produce ----------------
    Graph<OutEdgeWeighted> graph(spec, true);
    graph.num_nodes = (uint)n64; graph.num_edges = (uint)m64;
    graph.nodePointer = new uint[n64 + 1];
    gpuErrorcheck(cudaMallocHost(&graph.edgeList, (size_t)m64 * sizeof(OutEdgeWeighted)));
#pragma omp parallel for schedule(static)
    for (int64_t u = 0; u <= n64; ++u) graph.nodePointer[u] = (uint)g.row[u];
#pragma omp parallel for schedule(static)
    for (int64_t e = 0; e < m64; ++e) { graph.edgeList[e].end = (uint)g.adj[e].v; graph.edgeList[e].w8 = (uint)g.adj[e].w; }
    ext_release(&g);
    graph.outDegree = new unsigned int[n64];
    for (int64_t u = 0; u < n64; ++u) graph.outDegree[u] = graph.nodePointer[u + 1] - graph.nodePointer[u];
    graph.label1 = new bool[n64]; graph.label2 = new bool[n64]; graph.value = new unsigned int[n64];
    gpuErrorcheck(cudaMalloc(&graph.d_outDegree, n64 * sizeof(unsigned int)));
    gpuErrorcheck(cudaMalloc(&graph.d_value, n64 * sizeof(unsigned int)));
    gpuErrorcheck(cudaMalloc(&graph.d_label1, n64 * sizeof(bool)));
    gpuErrorcheck(cudaMalloc(&graph.d_label2, n64 * sizeof(bool)));

    Subgraph<OutEdgeWeighted> subgraph(graph.num_nodes, graph.num_edges);
    SubgraphGenerator<OutEdgeWeighted> subgen(graph);
    bool* d_finished; gpuErrorcheck(cudaMalloc(&d_finished, sizeof(bool)));

    for (int64_t s64 : sources) {
        const uint src = (uint)s64;
        std::vector<double> times, totals; int verified = -1; int64_t reached = 0; uint lastItr = 0;
        for (int r = 0; r < warm + runs; ++r) {
            // ---- sssp-async.cu main(), unchanged apart from the loop over runs ----
            for (unsigned int i = 0; i < graph.num_nodes; i++) { graph.value[i] = DIST_INFINITY; graph.label1[i] = true; graph.label2[i] = false; }
            graph.value[src] = 0;
            gpuErrorcheck(cudaMemcpy(graph.d_outDegree, graph.outDegree, graph.num_nodes * sizeof(unsigned int), cudaMemcpyHostToDevice));
            gpuErrorcheck(cudaMemcpy(graph.d_value, graph.value, graph.num_nodes * sizeof(unsigned int), cudaMemcpyHostToDevice));
            gpuErrorcheck(cudaMemcpy(graph.d_label1, graph.label1, graph.num_nodes * sizeof(bool), cudaMemcpyHostToDevice));
            gpuErrorcheck(cudaMemcpy(graph.d_label2, graph.label2, graph.num_nodes * sizeof(bool), cudaMemcpyHostToDevice));
            cudaDeviceSynchronize();
            const double t0 = now_ms();
            subgen.generate(graph, subgraph);
            for (unsigned int i = 0; i < graph.num_nodes; i++) graph.label1[i] = false;
            graph.label1[src] = true;
            gpuErrorcheck(cudaMemcpy(graph.d_label1, graph.label1, graph.num_nodes * sizeof(bool), cudaMemcpyHostToDevice));
            Partitioner<OutEdgeWeighted> partitioner;
            cudaDeviceSynchronize();
            const double t1 = now_ms();                       // Subway's timer.Start()
            uint gItr = 0; bool finished;
            while (subgraph.numActiveNodes > 0) {
                gItr++;
                partitioner.partition(subgraph, subgraph.numActiveNodes);
                for (int i = 0; i < (int)partitioner.numPartitions; i++) {
                    cudaDeviceSynchronize();
                    gpuErrorcheck(cudaMemcpy(subgraph.d_activeEdgeList, subgraph.activeEdgeList + partitioner.fromEdge[i],
                                             (size_t)(partitioner.partitionEdgeSize[i]) * sizeof(OutEdgeWeighted), cudaMemcpyHostToDevice));
                    cudaDeviceSynchronize();
                    mixLabels<<<partitioner.partitionNodeSize[i] / 512 + 1, 512>>>(subgraph.d_activeNodes, graph.d_label1, graph.d_label2,
                                                                                    partitioner.partitionNodeSize[i], partitioner.fromNode[i]);
                    uint itr = 0;
                    do {
                        itr++;
                        finished = true;
                        gpuErrorcheck(cudaMemcpy(d_finished, &finished, sizeof(bool), cudaMemcpyHostToDevice));
                        sssp_async<<<partitioner.partitionNodeSize[i] / 512 + 1, 512>>>(partitioner.partitionNodeSize[i], partitioner.fromNode[i],
                                                                                         partitioner.fromEdge[i], subgraph.d_activeNodes,
                                                                                         subgraph.d_activeNodesPointer, subgraph.d_activeEdgeList,
                                                                                         graph.d_outDegree, graph.d_value, d_finished,
                                                                                         (itr % 2 == 1) ? graph.d_label1 : graph.d_label2,
                                                                                         (itr % 2 == 1) ? graph.d_label2 : graph.d_label1);
                        cudaDeviceSynchronize();
                        gpuErrorcheck(cudaPeekAtLastError());
                        gpuErrorcheck(cudaMemcpy(&finished, d_finished, sizeof(bool), cudaMemcpyDeviceToHost));
                    } while (!(finished));
                }
                subgen.generate(graph, subgraph);
            }
            cudaDeviceSynchronize();
            const double t2 = now_ms();                       // Subway's timer.Finish()
            gpuErrorcheck(cudaMemcpy(graph.value, graph.d_value, graph.num_nodes * sizeof(uint), cudaMemcpyDeviceToHost));
            printf("  Subway src=%u run %d: %u global iterations, processing %.3f ms (with initial subgraph %.3f ms)%s\n", src, r, gItr,
                   t2 - t1, t2 - t0, r < warm ? " (warm-up)" : "");
            if (r >= warm) { times.push_back(t2 - t1); totals.push_back(t2 - t0); }
            lastItr = gItr;
            if (verified < 0) {
                const OutEdgeWeighted* el = graph.edgeList;
                verified = ext_certify_fn<uint, uint32_t>(n64, graph.nodePointer,
                                                          [el](int64_t e, int64_t& v, uint32_t& w) { v = el[e].end; w = el[e].w8; },
                                                          graph.value, (int64_t)src, (uint32_t)DIST_INFINITY, &reached) ? 1 : 0;
                printf("  certificate: %s (reached %lld)\n", verified ? "OK" : "WRONG", (long long)reached);
            }
        }
        char note[160];
        snprintf(note, sizeof note, "Subway-EuroSys20-sssp-async;with_initial_subgraph_ms=%.3f;global_iters=%u", ext_median(totals), lastItr);
        printf("  Subway src=%u: median processing %.3f ms, with initial subgraph %.3f ms\n", src, ext_median(times), ext_median(totals));
        ext_csv_row(csv, tag, gname, n64, m64, "Subway", "hybrid", (int64_t)src, times, verified, reached, note);
    }
    return 0;
}
