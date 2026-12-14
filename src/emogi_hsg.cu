// =============================================================================
// EMOGI (Min et al., VLDB 2021) on hetero_sssp's graphs.
// The SSSP kernels (kernel_coalesce, kernel_coalesce_chunk, update) are compiled
// unmodified from EMOGI's sssp.cu (8-byte edges, uint32 weights, native atomicMin:
// the version for EMOGI's 4-byte .bel.val inputs) or, with -DEMOGI_FLOAT, from
// sssp_float.cu (float weights, CAS-based AtomicMin; see PATCHES.md); only its
// file reader is replaced by an in-memory hand-over of the same graph, weights
// and sources hetero_sssp uses. The run loop below follows EMOGI's main():
// same allocation per memory mode, same initialisation, same timed region
// (cudaEvents around the iterate-until-unchanged loop), same page-cache flush
// between runs for UVM_READONLY.
//   --mem 2 (UVM_DIRECT, the EMOGI method: zero-copy over PCIe, default)
//   --mem 0 (GPUMEM, all in GPU memory)   --mem 1 (UVM_READONLY)
//   --type 2 (COALESCE_CHUNK, default)     --type 1 (COALESCE)
// =============================================================================
#define main emogi_original_main
#ifdef EMOGI_FLOAT
#include "sssp_float.cu"
static const WeightT EMOGI_INF = 1000000000.0f;                 // sssp_float.cu's initial cost
static const char* EMOGI_NAME = "EMOGI-float";
static const char* EMOGI_SRC = "sssp_float";
#else
#include "sssp.cu"
static const WeightT EMOGI_INF = 0xffffffffu;                   // sssp.cu: cudaMemset(costList, 0xFF)
static const char* EMOGI_NAME = "EMOGI";
static const char* EMOGI_SRC = "sssp";
#endif
#undef main
#include <limits>
#include "ext_api.hpp"
#include <omp.h>
#include <cstring>

static const char* mem_label(int m) { return m == GPUMEM ? "device" : m == UVM_READONLY ? "uvm" : "zerocopy"; }

int main(int argc, char** argv) {
    std::string spec, csv, tag = "ooct", srcin, cache_dir; int nsrc = 1, runs = 3, warm = 1, memi = UVM_DIRECT, typ = COALESCE_CHUNK;
    float wscale = 1000.f; uint64_t seed = 42; int device = 0;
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
        else if (a == "--mem") memi = atoi(nx().c_str());
        else if (a == "--type") typ = atoi(nx().c_str());
        else if (a == "--wscale") wscale = (float)atof(nx().c_str());
        else if (a == "--seed") seed = strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--cache-dir") cache_dir = nx();
        else { fprintf(stderr, "usage: emogi_hsg --graph G [--mem 0|1|2] [--type 1|2] [--sources K|--sources-in f] [--runs R] [--wscale S] [--csv f]\n"); return 1; }
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
#ifndef EMOGI_FLOAT
    if (!(wscale > 0)) { fprintf(stderr, "EMOGI sssp.cu needs integer weights: use --wscale > 0\n"); return 1; }
#endif
    const mem_type mem = (mem_type)memi; const impl_type type = (impl_type)typ;
    checkCudaErrors(cudaSetDevice(device));

    ExtCSR g;
    if (!ext_load(spec.c_str(), seed, wscale, srcin.c_str(), nsrc, cache_dir.c_str(), &g)) { fprintf(stderr, "cannot load %s\n", spec.c_str()); return 1; }
    const uint64_t vertex_count = (uint64_t)g.n, edge_count = (uint64_t)g.m;
    printf("[%s/%s.cu] graph %s: n=%llu m=%llu  mem=%s type=%d  weights=round(w*%g)\n", EMOGI_NAME, EMOGI_SRC, g.name.c_str(),
           (unsigned long long)vertex_count, (unsigned long long)edge_count, mem_label(mem), (int)type, wscale);
    const std::string gname = g.name; const std::vector<int64_t> sources = g.sources;

    // ---------------- EMOGI's arrays (same types and memory kinds as its main) ----------------
    const uint64_t vertex_size = (vertex_count + 1) * sizeof(uint64_t);
    const uint64_t edge_size = edge_count * sizeof(EdgeT), weight_size = edge_count * sizeof(WeightT);
    uint64_t* vertexList_h = (uint64_t*)malloc(vertex_size);
    EdgeT* edgeList_h = nullptr; WeightT* weightList_h = nullptr;      // host copies (GPUMEM)
    EdgeT* edgeList_d = nullptr; WeightT* weightList_d = nullptr;
    if (mem == GPUMEM) {
        edgeList_h = (EdgeT*)malloc(edge_size); weightList_h = (WeightT*)malloc(weight_size);
        if (!edgeList_h || !weightList_h) { fprintf(stderr, "host allocation failed\n"); return 1; }
    } else {
        checkCudaErrors(cudaMallocManaged((void**)&edgeList_d, edge_size));
        checkCudaErrors(cudaMallocManaged((void**)&weightList_d, weight_size));
        edgeList_h = edgeList_d; weightList_h = weightList_d;           // managed memory is host-accessible
    }
#pragma omp parallel for schedule(static)
    for (int64_t u = 0; u <= g.n; ++u) vertexList_h[u] = (uint64_t)g.row[u];
#pragma omp parallel for schedule(static)
    for (int64_t e = 0; e < g.m; ++e) { edgeList_h[e] = (EdgeT)g.adj[e].v; weightList_h[e] = (WeightT)g.adj[e].w; }
    ext_release(&g);                                                   // free our copy before the GPU allocations

    if (mem == GPUMEM) {
        checkCudaErrors(cudaMalloc((void**)&edgeList_d, edge_size));
        checkCudaErrors(cudaMalloc((void**)&weightList_d, weight_size));
    } else if (mem == UVM_READONLY) {
        checkCudaErrors(cudaMemAdvise(edgeList_d, edge_size, cudaMemAdviseSetReadMostly, device));
        checkCudaErrors(cudaMemAdvise(weightList_d, weight_size, cudaMemAdviseSetReadMostly, device));
    } else {
        checkCudaErrors(cudaMemAdvise(edgeList_d, edge_size, cudaMemAdviseSetAccessedBy, device));
        checkCudaErrors(cudaMemAdvise(weightList_d, weight_size, cudaMemAdviseSetAccessedBy, device));
    }
    WeightT* costList_h = (WeightT*)malloc(vertex_count * sizeof(WeightT));
    for (uint64_t i = 0; i < vertex_count; i++) costList_h[i] = EMOGI_INF;
    uint64_t* vertexList_d; bool *label_d, *changed_d; WeightT *costList_d, *newCostList_d;
    checkCudaErrors(cudaMalloc((void**)&vertexList_d, vertex_size));
    checkCudaErrors(cudaMalloc((void**)&label_d, vertex_count * sizeof(bool)));
    checkCudaErrors(cudaMalloc((void**)&changed_d, sizeof(bool)));
    checkCudaErrors(cudaMalloc((void**)&costList_d, vertex_count * sizeof(WeightT)));
    checkCudaErrors(cudaMalloc((void**)&newCostList_d, vertex_count * sizeof(WeightT)));
    checkCudaErrors(cudaMemcpy(vertexList_d, vertexList_h, vertex_size, cudaMemcpyHostToDevice));
    if (mem == GPUMEM) {
        checkCudaErrors(cudaMemcpy(edgeList_d, edgeList_h, edge_size, cudaMemcpyHostToDevice));
        checkCudaErrors(cudaMemcpy(weightList_d, weightList_h, weight_size, cudaMemcpyHostToDevice));
    }
    const uint64_t numthreads = BLOCK_SIZE;
    uint64_t numblocks_kernel = type == COALESCE ? ((vertex_count * WARP_SIZE + numthreads) / numthreads)
                                                 : ((vertex_count * (WARP_SIZE / CHUNK_SIZE) + numthreads) / numthreads);
    uint64_t numblocks_update = ((vertex_count + numthreads) / numthreads);
    dim3 blockDim_kernel(BLOCK_SIZE, (numblocks_kernel + BLOCK_SIZE) / BLOCK_SIZE);
    dim3 blockDim_update(BLOCK_SIZE, (numblocks_update + BLOCK_SIZE) / BLOCK_SIZE);
    cudaEvent_t start, end; checkCudaErrors(cudaEventCreate(&start)); checkCudaErrors(cudaEventCreate(&end));
    std::vector<WeightT> dist(vertex_count);

    for (int64_t src64 : sources) {
        const uint64_t src = (uint64_t)src64;
        std::vector<double> times; int verified = -1; int64_t reached = 0; unsigned iters = 0;
        for (int r = 0; r < warm + runs; ++r) {
            WeightT zero = 0; bool one = true, changed_h;
            checkCudaErrors(cudaMemcpy(costList_d, costList_h, vertex_count * sizeof(WeightT), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemcpy(newCostList_d, costList_h, vertex_count * sizeof(WeightT), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemset(label_d, 0x0, vertex_count * sizeof(bool)));
            checkCudaErrors(cudaMemcpy(&label_d[src], &one, sizeof(bool), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemcpy(&costList_d[src], &zero, sizeof(WeightT), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemcpy(&newCostList_d[src], &zero, sizeof(WeightT), cudaMemcpyHostToDevice));
            unsigned iter = 0;
            checkCudaErrors(cudaEventRecord(start, 0));
            do {
                changed_h = false;
                checkCudaErrors(cudaMemcpy(changed_d, &changed_h, sizeof(bool), cudaMemcpyHostToDevice));
                if (type == COALESCE)
                    kernel_coalesce<<<blockDim_kernel, numthreads>>>(label_d, costList_d, newCostList_d, vertex_count, vertexList_d, edgeList_d, weightList_d);
                else
                    kernel_coalesce_chunk<<<blockDim_kernel, numthreads>>>(label_d, costList_d, newCostList_d, vertex_count, vertexList_d, edgeList_d, weightList_d);
                update<<<blockDim_update, numthreads>>>(label_d, costList_d, newCostList_d, vertex_count, changed_d);
                iter++;
                checkCudaErrors(cudaMemcpy(&changed_h, changed_d, sizeof(bool), cudaMemcpyDeviceToHost));
            } while (changed_h);
            checkCudaErrors(cudaEventRecord(end, 0));
            checkCudaErrors(cudaEventSynchronize(end));
            float ms = 0; checkCudaErrors(cudaEventElapsedTime(&ms, start, end));
            printf("  %s src=%llu run %d: %u iterations, %.3f ms%s\n", EMOGI_NAME, (unsigned long long)src, r, iter, ms, r < warm ? " (warm-up)" : "");
            if (r >= warm) times.push_back(ms);
            iters = iter;
            if (verified < 0) {
                checkCudaErrors(cudaMemcpy(dist.data(), costList_d, vertex_count * sizeof(WeightT), cudaMemcpyDeviceToHost));
                verified = ext_certify<uint64_t, EdgeT, WeightT, WeightT>((int64_t)vertex_count, vertexList_h, edgeList_h, weightList_h,
                                                                           dist.data(), (int64_t)src, EMOGI_INF, &reached) ? 1 : 0;
                printf("  certificate: %s (reached %lld)\n", verified ? "OK" : "WRONG", (long long)reached);
            }
            if (mem == UVM_READONLY && r + 1 < warm + runs) {      // EMOGI: flush the GPU page cache between runs
                EdgeT* et; WeightT* wt;
                checkCudaErrors(cudaMallocManaged((void**)&et, edge_size)); checkCudaErrors(cudaMallocManaged((void**)&wt, weight_size));
                memcpy(et, edgeList_d, edge_size); memcpy(wt, weightList_d, weight_size);
                checkCudaErrors(cudaFree(edgeList_d)); checkCudaErrors(cudaFree(weightList_d));
                edgeList_d = edgeList_h = et; weightList_d = weightList_h = wt;
                checkCudaErrors(cudaMemAdvise(edgeList_d, edge_size, cudaMemAdviseSetReadMostly, device));
                checkCudaErrors(cudaMemAdvise(weightList_d, weight_size, cudaMemAdviseSetReadMostly, device));
            }
        }
        printf("  %s src=%llu: median %.3f ms over %zu runs (%u iterations)\n", EMOGI_NAME, (unsigned long long)src, ext_median(times), times.size(), iters);
        ext_csv_row(csv, tag, gname, (int64_t)vertex_count, (int64_t)edge_count, EMOGI_NAME, mem_label(mem), (int64_t)src, times,
                    verified, reached, std::string("EMOGI-VLDB21-") + EMOGI_SRC + "-type" + std::to_string((int)type));
    }
    return 0;
}
