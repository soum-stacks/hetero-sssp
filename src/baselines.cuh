// =============================================================================
// In-harness GPU baselines (same graph store, same weights, same timer):
//   * GPU-BF       : data-driven frontier Bellman-Ford (advance + dedup filter),
//                    i.e. the algorithm of Gunrock's own SSSP.
//   * NearFar      : Delta-stepping with near/far piles (Davidson et al.,
//                    IPDPS'14), fixed Delta.
//   * DeltaStar    : Delta*-stepping (Dong et al., SPAA'21) -- sliding window
//                    theta = min(frontier) + Delta, fixed Delta.
//   * PStep        : rho/p-stepping (Dong et al., SPAA'21) -- extract the ~p
//                    closest frontier vertices each step, fixed p.
// Every edge expansion uses the same load balancing as Gunrock's SSSP
// (advance<load_balance_t::block_mapped>): each block takes 256 consecutive
// frontier vertices, prefix-sums their degrees, and its threads walk the
// block's edges consecutively (coalesced), so a hub is shared by a whole block
// instead of one thread. One host synchronisation per step, like Gunrock.
// =============================================================================
#pragma once
#include "engine.cuh"

struct BaseState {
    float* dist = nullptr; int *st1 = nullptr, *st2 = nullptr;
    int *A = nullptr, *B = nullptr, *C = nullptr, *D = nullptr; int* cnt = nullptr;
    unsigned long long* relax = nullptr; unsigned int* umin = nullptr;
    int n = 0; bool ok = false;
    bool init(int n_) {
        n = n_; size_t N = (size_t)std::max(n, 1); bool g = true;
        auto M = [&](void** p, size_t b) { if (g && cudaMalloc(p, b) != cudaSuccess) { g = false; cudaGetLastError(); } };
        M((void**)&dist, N * 4); M((void**)&st1, N * 4); M((void**)&st2, N * 4);
        M((void**)&A, N * 4); M((void**)&B, N * 4); M((void**)&C, N * 4); M((void**)&D, N * 4);
        M((void**)&cnt, 8 * sizeof(int)); M((void**)&relax, sizeof(unsigned long long)); M((void**)&umin, sizeof(unsigned));
        if (!g) { release(); return false; }
        ok = true; return true;
    }
    void release() {
        void* ps[] = {dist, st1, st2, A, B, C, D, cnt, relax, umin};
        for (void* p : ps) if (p) cudaFree(p);
        dist = nullptr; st1 = st2 = A = B = C = D = cnt = nullptr; relax = nullptr; umin = nullptr; ok = false;
    }
    ~BaseState() { release(); }
    void reset(int src) {
        k_init_dist<<<std::min((n + BLK - 1) / BLK, 65535), BLK>>>(dist, n, src, A);
        CUDA_CHECK(cudaMemset(st1, 0, (size_t)n * 4)); CUDA_CHECK(cudaMemset(st2, 0, (size_t)n * 4));
        CUDA_CHECK(cudaMemset(cnt, 0, 8 * sizeof(int))); CUDA_CHECK(cudaMemset(relax, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

// ---------------- block-mapped load-balanced advance ----------------
struct BMSmem {
    cub::BlockScan<long long, BLK>::TempStorage scan;
    long long ex[BLK];          // exclusive prefix of degrees
    long long beg[BLK];         // index of the vertex's first edge in A
    const Edge* A[BLK];
    int u[BLK];
    float du[BLK];
};
// Calls f(u, d[u], edge) for every out-edge of fin[blockIdx*BLK .. +BLK); returns edges visited.
template <class F>
__device__ __forceinline__ unsigned long long bm_advance(const DevGraph& g, const float* dist, const int* fin, int nin,
                                                         BMSmem& sm, F& f) {
    const int t = threadIdx.x, i = blockIdx.x * BLK + t;
    long long deg = 0;
    if (i < nin) {
        int u = fin[i]; const Edge* A; long long off; adj_base(g, u, A, off);
        long long b = __ldg(g.row + u); deg = __ldg(g.row + u + 1) - b;
        sm.u[t] = u; sm.du[t] = __ldcg(dist + u); sm.A[t] = A; sm.beg[t] = b - off;
    }
    long long ex, total;
    cub::BlockScan<long long, BLK>(sm.scan).ExclusiveSum(deg, ex, total);
    sm.ex[t] = ex;
    __syncthreads();
    const int nv = min(BLK, nin - (int)blockIdx.x * BLK);
    unsigned long long r = 0;
    for (long long e = t; e < total; e += BLK) {
        int lo = 0, hi = nv - 1;                       // last j with ex[j] <= e (it has deg > 0)
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (sm.ex[mid] <= e) lo = mid; else hi = mid - 1; }
        Edge E = load_edge(sm.A[lo], sm.beg[lo] + (e - sm.ex[lo]));
        f(sm.du[lo], E); ++r;
    }
    return r;
}

// ---------------- GPU-BF (frontier) ----------------
__global__ void __launch_bounds__(BLK) kb_bf(DevGraph g, float* dist, int* stamp, const int* fin, int nin, int* fout, int* cnt, int it,
                                             unsigned long long* rel) {
    __shared__ BMSmem sm;
    auto f = [&](float du, const Edge& E) {
        float nd = du + E.w;
        if (nd < __ldcg(dist + E.v)) {
            float old = atomicMinF(dist + E.v, nd);
            if (nd < old && atomicExch(stamp + E.v, it) != it) fout[warp_agg_inc(cnt)] = E.v;
        }
    };
    unsigned long long r = bm_advance(g, dist, fin, nin, sm, f);
    if (r) atomicAdd(rel, r);
}

// ---------------- Near-Far ----------------
// relax near pile; targets < thr -> near_out, else -> far (appended)
__global__ void __launch_bounds__(BLK) kb_nf_relax(DevGraph g, float* dist, int* qst, int* fst, const int* fin, int nin, int* nout,
                                                   int* fpile, int* cnt /*0:near 1:far*/, int fbase, float thr, int it, int gen,
                                                   unsigned long long* rel) {
    __shared__ BMSmem sm;
    auto f = [&](float du, const Edge& E) {
        float nd = du + E.w;
        if (nd < __ldcg(dist + E.v)) {
            float old = atomicMinF(dist + E.v, nd);
            if (nd < old) {
                if (nd < thr) { if (atomicExch(qst + E.v, it) != it) nout[warp_agg_inc(cnt + 0)] = E.v; }
                else          { if (atomicExch(fst + E.v, gen) != gen) fpile[fbase + warp_agg_inc(cnt + 1)] = E.v; }
            }
        }
    };
    unsigned long long r = bm_advance(g, dist, fin, nin, sm, f);
    if (r) atomicAdd(rel, r);
}
__global__ void kb_nf_split(float* dist, int* qst, int* fst, const int* fin, int nin, int* nout, int* fout, int* cnt,
                            float settled, float thr, int it, int gen) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nin) return;
    int v = fin[i]; float d = __ldcg(dist + v);
    if (d < settled) return;
    if (d < thr) { if (atomicExch(qst + v, it) != it) nout[warp_agg_inc(cnt + 0)] = v; }
    else         { if (atomicExch(fst + v, gen) != gen) fout[warp_agg_inc(cnt + 1)] = v; }
}

// ---------------- sliding window (Delta* / p) ----------------
__global__ void kb_min(const float* dist, const int* F, int nf, unsigned int* out) {
    __shared__ float sm[BLK / 32];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float d = (i < nf) ? __ldcg(dist + F[i]) : INF_F;
    for (int k = 16; k > 0; k >>= 1) d = fminf(d, __shfl_down_sync(0xffffffffu, d, k));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = d;
    __syncthreads();
    if (threadIdx.x == 0) { float m = INF_F; for (int k = 0; k < BLK / 32; ++k) m = fminf(m, sm[k]); atomicMin(out, f_to_bits(m)); }
}
__global__ void kb_quantile(const float* dist, const int* F, int nf, int p, unsigned int* out) {
    __shared__ float sv[BLK];
    int i = threadIdx.x;
    long long pos = (long long)i * nf / BLK;
    sv[i] = (nf > 0) ? __ldcg(dist + F[pos]) : INF_F;
    __syncthreads();
    for (int k = 2; k <= BLK; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = i ^ j;
            if (ixj > i) { bool up = ((i & k) == 0); float a = sv[i], b = sv[ixj]; if ((a > b) == up) { sv[i] = b; sv[ixj] = a; } }
            __syncthreads();
        }
    if (i == 0) { long long idx = (long long)BLK * p / (nf > 0 ? nf : 1); if (idx >= BLK) idx = BLK - 1; *out = f_to_bits(sv[idx]); }
}
// partition frontier F: d <= theta -> X (extracted, inF cleared), else -> R (kept)
__global__ void kb_extract(const float* dist, int* inF, const int* F, int nf, int* X, int* R, int* cnt, float theta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) return;
    int u = F[i]; float d = __ldcg(dist + u);
    if (d <= theta) { inF[u] = 0; X[warp_agg_inc(cnt + 0)] = u; }
    else            { R[warp_agg_inc(cnt + 1)] = u; }
}
__global__ void __launch_bounds__(BLK) kb_sw_relax(DevGraph g, float* dist, int* inF, const int* X, int nx, int* R, int* cnt,
                                                   unsigned long long* rel) {
    __shared__ BMSmem sm;
    auto f = [&](float du, const Edge& E) {
        float nd = du + E.w;
        if (nd < __ldcg(dist + E.v)) {
            float old = atomicMinF(dist + E.v, nd);
            if (nd < old && atomicExch(inF + E.v, 1) == 0) R[warp_agg_inc(cnt + 1)] = E.v;
        }
    };
    unsigned long long r = bm_advance(g, dist, X, nx, sm, f);
    if (r) atomicAdd(rel, r);
}

inline unsigned grid_of(long long n) { return (unsigned)std::max<long long>(1, (n + BLK - 1) / BLK); }

struct BaseStats { double ms = 0; int steps = 0; unsigned long long relax = 0; bool ok = true; std::string err; };

inline void finish_stats(BaseStats& r, BaseState& b, cudaEvent_t e0, cudaEvent_t e1) {
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); r.ms = ms;
    CUDA_CHECK(cudaMemcpy(&r.relax, b.relax, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    cudaError_t ce = cudaGetLastError(); if (ce != cudaSuccess) { r.ok = false; r.err = cudaGetErrorString(ce); }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

inline BaseStats run_bf(const DevGraph& g, BaseState& b, int src) {
    BaseStats r; b.reset(src);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
    int *fin = b.A, *fout = b.B; int nin = 1, it = 1;
    while (nin > 0) {
        CUDA_CHECK(cudaMemsetAsync(b.cnt, 0, sizeof(int)));
        kb_bf<<<grid_of(nin), BLK>>>(g, b.dist, b.st1, fin, nin, fout, b.cnt, it, b.relax);
        CUDA_CHECK(cudaMemcpy(&nin, b.cnt, sizeof(int), cudaMemcpyDeviceToHost));
        std::swap(fin, fout); ++it;
    }
    r.steps = it - 1; finish_stats(r, b, e0, e1); return r;
}

inline BaseStats run_nearfar(const DevGraph& g, BaseState& b, int src, float delta) {
    BaseStats r; b.reset(src);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
    int *nin_b = b.A, *nout_b = b.B, *far = b.C, *far2 = b.D;
    int nin = 1, nfar = 0, it = 1, gen = 1; float thr = delta, settled = 0.f;
    int h[2];
    while (true) {
        while (nin > 0) {
            CUDA_CHECK(cudaMemsetAsync(b.cnt, 0, 2 * sizeof(int)));
            kb_nf_relax<<<grid_of(nin), BLK>>>(g, b.dist, b.st1, b.st2, nin_b, nin, nout_b, far, b.cnt, nfar, thr, it, gen, b.relax);
            CUDA_CHECK(cudaMemcpy(h, b.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            nin = h[0]; nfar += h[1]; std::swap(nin_b, nout_b); ++it; r.steps++;
        }
        if (nfar == 0) break;
        settled = thr; thr = thr + delta; ++gen;
        CUDA_CHECK(cudaMemsetAsync(b.cnt, 0, 2 * sizeof(int)));
        kb_nf_split<<<grid_of(nfar), BLK>>>(b.dist, b.st1, b.st2, far, nfar, nin_b, far2, b.cnt, settled, thr, it, gen);
        CUDA_CHECK(cudaMemcpy(h, b.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        nin = h[0]; nfar = h[1]; std::swap(far, far2); ++it; r.steps++;
    }
    finish_stats(r, b, e0, e1); return r;
}

// sliding window: use_p=false -> Delta*-stepping (theta = min + delta); true -> p-stepping
inline BaseStats run_sliding(const DevGraph& g, BaseState& b, int src, bool use_p, float delta, int p) {
    BaseStats r; b.reset(src);
    // b.st1 = inF flags ; frontier in A/B ; extracted in C
    CUDA_CHECK(cudaMemset(b.st1 + src, 0, 4));
    int one = 1; CUDA_CHECK(cudaMemcpy(b.st1 + src, &one, 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
    int *F = b.A, *R = b.B, *X = b.C; int nf = 1; int h[2]; unsigned ub;
    while (nf > 0) {
        float theta;
        if (!use_p || nf <= p) {
            unsigned inf = 0x7f7fffffu; CUDA_CHECK(cudaMemcpyAsync(b.umin, &inf, 4, cudaMemcpyHostToDevice));
            if (!use_p) {
                kb_min<<<grid_of(nf), BLK>>>(b.dist, F, nf, b.umin);
                CUDA_CHECK(cudaMemcpy(&ub, b.umin, 4, cudaMemcpyDeviceToHost));
                theta = bits_to_f(ub) + delta;
            } else theta = INF_F;   // fewer than p vertices: take all
        } else {
            kb_quantile<<<1, BLK>>>(b.dist, F, nf, p, b.umin);
            CUDA_CHECK(cudaMemcpy(&ub, b.umin, 4, cudaMemcpyDeviceToHost));
            theta = bits_to_f(ub);
        }
        CUDA_CHECK(cudaMemsetAsync(b.cnt, 0, 2 * sizeof(int)));
        kb_extract<<<grid_of(nf), BLK>>>(b.dist, b.st1, F, nf, X, R, b.cnt, theta);
        CUDA_CHECK(cudaMemcpy(h, b.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        int nx = h[0];
        if (nx > 0) kb_sw_relax<<<grid_of(nx), BLK>>>(g, b.dist, b.st1, X, nx, R, b.cnt, b.relax);
        CUDA_CHECK(cudaMemcpy(h, b.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        nf = h[1]; std::swap(F, R); r.steps++;
    }
    finish_stats(r, b, e0, e1); return r;
}
