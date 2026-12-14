// =============================================================================
// Hetero-SSSP v4 -- GPU engine
//
//  (1) Topology-based kernel dispatch inside every pass (Merrill-style fused
//      tiers):  block-per-vertex (deg >= block_t), warp-per-vertex
//      (deg >= warp_t), thread-per-vertex (rest), plus a grid-cooperative
//      tier for extreme hubs (deg >= huge_t) in the wide executor.
//  (2) Phase-adaptive hybrid execution: large frontiers run as throughput-
//      oriented BSP kernel launches ("wide"); small frontiers run inside ONE
//      persistent cooperative kernel that executes thousands of passes with
//      grid.sync() only -- no launches, no host round trips ("persistent").
//  (3) Adaptive window: Delta tuned on-line from redundancy/parallelism, or
//      p-stepping quantile windows (social graphs).
//  (4) Light/heavy deferral over weight-sorted adjacency lists.
//  (5) Heterogeneous memory: adjacency in device memory, in pinned host
//      memory (zero-copy over PCIe), in UVM, or split device/host (hybrid,
//      for graphs larger than the GPU memory).
// =============================================================================
#pragma once
#include "common.cuh"
#include "sssp_control.h"
#include "graph.hpp"
#include <cooperative_groups.h>
#include <cub/cub.cuh>
namespace cg = cooperative_groups;

#define BLK 256

enum MemMode : int { MEM_DEVICE = 0, MEM_ZEROCOPY = 1, MEM_UVM = 2, MEM_HYBRID = 3, MEM_HYBRID_PREFIX = 4 };
inline bool is_hybrid_mode(int m) { return m == MEM_HYBRID || m == MEM_HYBRID_PREFIX; }
inline const char* mem_name(int m) {
    switch (m) { case MEM_DEVICE: return "device"; case MEM_ZEROCOPY: return "zerocopy";
                 case MEM_UVM: return "uvm"; case MEM_HYBRID: return "hybrid"; case MEM_HYBRID_PREFIX: return "hybrid-prefix"; }
    return "?";
}

constexpr unsigned NOT_DEV = 0xffffffffu;
struct DevGraph {
    int n; long long m;
    const eid_t* row;       // device
    const Edge*  adj;       // every list, indexed by global edge id: device array (device/uvm) or
                            // mapped pinned host memory (zerocopy, and the host-resident lists of hybrid)
    const Edge*  dadj;      // hybrid: device copies of the device-resident lists (compact)
    const unsigned* dpos;   // hybrid: dpos[u] = start of u's list in dadj, or NOT_DEV (host-resident)
    int          all_host;  // zerocopy: every list is host-resident
    const uint8_t* leaf;    // leaf[v]=1: degree-1 vertex of a symmetric graph (null = no pruning)
};

struct TraceRec { int pass, type, nq, np, ns, exec; float hi, delta; };

// One chunk of a hub's adjacency range for the grid-cooperative tier.
struct HubChunk { long long e0, e1; int u; float du; };
constexpr int HUGE_CH = 2048;          // edges per chunk
constexpr int HUGE_T_MIN = 4096;       // smallest allowed hub threshold (bounds the chunk buffer)

struct DevState {
    float* dist;
    int *qstamp, *fstamp, *sstamp;
    int *Q0, *Q1, *P0, *P1, *S, *huge;
    HubChunk* chunks; long long chunk_cap;
    PassOut* out;   // 3 rotating slots
    TraceRec* trace; int trace_cap; int* trace_n;
};

// ----------------------------------------------------------------------------
// device helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ float atomicMinF(float* a, float v) {
    return __int_as_float(atomicMin(reinterpret_cast<int*>(a), __float_as_int(v)));   // valid for v >= 0
}
__device__ __forceinline__ int warp_agg_inc(int* ctr) {
    cg::coalesced_group g = cg::coalesced_threads();
    int base = 0;
    if (g.thread_rank() == 0) base = atomicAdd(ctr, (int)g.size());
    return g.shfl(base, 0) + (int)g.thread_rank();
}
__device__ __forceinline__ Edge load_edge(const Edge* A, long long idx) {
    int2 x = __ldg(reinterpret_cast<const int2*>(A + idx));
    Edge e; e.v = x.x; e.w = __int_as_float(x.y); return e;
}
// Edge e of u's list (global id row[u] <= e < row[u+1]) is A[e - off].
__device__ __forceinline__ void adj_base(const DevGraph& g, int u, const Edge*& A, long long& off) {
    if (g.dpos) {
        const unsigned d = __ldg(g.dpos + u);
        if (d != NOT_DEV) { A = g.dadj; off = (long long)__ldg(g.row + u) - (long long)d; return; }
    }
    A = g.adj; off = 0;
}
// Host-resident list: read over PCIe (zero-copy), so it is read in full, once per
// processing, with 128-byte aligned warp/block requests (host address = adj + e).
__device__ __forceinline__ bool is_host(const DevGraph& g, int u) {
    return g.dpos ? (__ldg(g.dpos + u) == NOT_DEV) : (g.all_host != 0);
}
__device__ __forceinline__ int* qbuf(const DevState& s, int sel) { return sel ? s.Q1 : s.Q0; }
__device__ __forceinline__ int* pbuf(const DevState& s, int sel) { return sel ? s.P1 : s.P0; }

enum Kind : int { K_LIGHT = 0, K_ALL = 1, K_HEAVY = 2 };

struct LocalAcc { unsigned long long relax, upd; float pmin; };

typedef cub::BlockScan<int, 256> BScan;
struct TileSmem {                       // one instance per block, shared by all tile kinds
    typename BScan::TempStorage scan_tmp;
    int g_off[256], g_u[256]; long long g_rb[256]; float g_du[256];
    int owner, bu, bhost; float bdu; long long bb, be, bk;
};

// Per-pass constants, copied into registers.
struct PassCtx {
    const uint8_t* leaf;
    int pass, epoch, pstamp;
    float hi, hi_next;
    int* qout; int* pout; int pbase;
    PassOut* o;
};

template <int KIND>
__device__ __forceinline__ void relax_target(const DevState& s, const PassCtx& x, int v, float nd, LocalAcc& acc) {
    if (nd < __ldcg(s.dist + v)) {
        float old = atomicMinF(s.dist + v, nd);
        if (nd < old) {
            acc.upd++;
            // degree-1 vertex: its only edge leads back to the vertex that just reached it,
            // so it can never improve anything -> distance is final, never queued
            if (x.leaf && __ldg(x.leaf + v)) return;
            bool toQ = (KIND == K_LIGHT) ? true : (KIND == K_ALL ? (nd < x.hi) : (nd < x.hi_next));
            if (toQ) {
                if (atomicExch(s.qstamp + v, x.pass) != x.pass) { int p = warp_agg_inc(&x.o->qcnt); x.qout[p] = v; }
            } else {
                if (atomicExch(s.fstamp + v, x.pstamp) != x.pstamp) { int p = warp_agg_inc(&x.o->pcnt); x.pout[x.pbase + p] = v; }
                acc.pmin = fminf(acc.pmin, nd);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Light/heavy boundary of one adjacency list, found by a whole warp: the first
// index k in [lo, hi) with du + w[k] >= th (weights are sorted ascending), or hi.
// Lanes first test the 32 leading edges (coalesced; the common case for light
// passes), then narrow the rest 32-ary. All 32 lanes call with equal arguments.
// Replaces chunk-by-chunk scanning, which loaded up to 31 (warp) / 255 (block)
// edges past the boundary of every vertex in every pass.
// ----------------------------------------------------------------------------
__device__ __forceinline__ long long warp_boundary(const Edge* A, long long off, long long lo, long long hi,
                                                   float du, float th, int lane) {
    const unsigned FULL = 0xffffffffu;
    {
        const long long idx = lo + lane;
        const bool pr = (idx >= hi) || (du + load_edge(A, idx - off).w >= th);
        const unsigned b = __ballot_sync(FULL, pr);
        if (b) return lo + (__ffs(b) - 1);
        lo += 32;
    }
    while (hi - lo > 32) {
        const long long step = (hi - lo + 31) >> 5;
        const long long idx = lo + (long long)lane * step;
        const bool pr = (idx >= hi) || (du + load_edge(A, idx - off).w >= th);
        const unsigned b = __ballot_sync(FULL, pr);
        if (b == 0) { lo += 31 * step + 1; continue; }
        const int f = __ffs(b) - 1;
        if (f == 0) return lo;
        const long long nhi = lo + (long long)f * step;   // predicate true here, or past the end
        if (nhi < hi) hi = nhi;
        lo = lo + (long long)(f - 1) * step + 1;          // predicate false just before
    }
    const long long idx = lo + lane;
    const bool pr = (idx >= hi) || (du + load_edge(A, idx - off).w >= th);
    const unsigned b = __ballot_sync(FULL, pr);
    return b ? lo + (__ffs(b) - 1) : hi;
}

// ----------------------------------------------------------------------------
// Tiered processing of a tile of BLK work items (all threads of the block call)
// ----------------------------------------------------------------------------
template <int KIND>
__device__ void process_tile(const DevGraph& g, const DevState& s, const PassCtx& x, const Params& p,
                             const int* items, int n_items, int base, int huge_t, int ns_base,
                             LocalAcc& acc, TileSmem& sm) {
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned FULL = 0xffffffffu;

    int u = -1; float du = 0.f; long long beg = 0, end = 0; long long deg = 0;
    bool host_res = false;
    const int i = base + tid;
    if (i < n_items) {
        u = __ldcg(items + i);
        du = __ldcg(s.dist + u);
        beg = __ldg(g.row + u); end = __ldg(g.row + u + 1);
        deg = end - beg;
        host_res = is_host(g, u);
        // short host-resident lists are relaxed whole in the light pass (no light/heavy
        // split over PCIe: no boundary search, no second partial read), so skip here
        if (KIND == K_HEAVY && host_res && deg < p.host_full) deg = 0;
        if (KIND != K_HEAVY) {   // record "processed in this bucket" once (settled list)
            if (atomicExch(s.sstamp + u, x.epoch) != x.epoch) { int q = warp_agg_inc(&x.o->scnt); s.S[ns_base + q] = u; }
        }
        if (deg >= huge_t) { int q = warp_agg_inc(&x.o->hcnt); s.huge[q] = u; deg = 0; }
    }

    if (p.tiers) {
        // ---------------- Tier 3: block per vertex ----------------
        while (true) {
            __syncthreads();
            if (tid == 0) sm.owner = -1;
            __syncthreads();
            if (deg >= p.block_t) sm.owner = tid;
            __syncthreads();
            const int owner = sm.owner;
            if (owner < 0) break;
            if (tid == owner) { sm.bu = u; sm.bdu = du; sm.bb = beg; sm.be = end; sm.bhost = host_res ? 1 : 0; deg = 0; }
            __syncthreads();
            const int bu = sm.bu; const float bdu = sm.bdu; const long long bb = sm.bb, be = sm.be;
            const bool bhost = sm.bhost != 0;
            const Edge* A; long long off; adj_base(g, bu, A, off);
            if (KIND == K_ALL || (KIND == K_LIGHT && bhost && be - bb < p.host_full)) {
                for (long long e = (bhost ? (bb & ~15LL) : bb) + tid; e < be; e += BLK) {
                    if (e < bb) continue;
                    Edge E = load_edge(A, e - off); acc.relax++; relax_target<K_ALL>(s, x, E.v, bdu + E.w, acc);
                }
            } else {
                if (tid < 32) { long long k = warp_boundary(A, off, bb, be, bdu, x.hi, tid); if (tid == 0) sm.bk = k; }
                __syncthreads();
                const long long bk = sm.bk;
                const long long r0 = (KIND == K_HEAVY) ? bk : bb, r1 = (KIND == K_HEAVY) ? be : bk;
                for (long long e = (bhost ? (r0 & ~15LL) : r0) + tid; e < r1; e += BLK) {
                    if (e < r0) continue;
                    Edge E = load_edge(A, e - off); acc.relax++; relax_target<KIND>(s, x, E.v, bdu + E.w, acc);
                }
            }
        }
        // ---------------- Tier 2: warp per vertex ----------------
        while (true) {
            const bool want = (deg >= p.warp_t) || (host_res && deg > 0);
            const unsigned msk = __ballot_sync(FULL, want);
            if (msk == 0) break;
            const int ld = __ffs(msk) - 1;
            const int wu = __shfl_sync(FULL, u, ld);
            const float wdu = __shfl_sync(FULL, du, ld);
            const long long wb = __shfl_sync(FULL, beg, ld), we = __shfl_sync(FULL, end, ld);
            const bool whost = __shfl_sync(FULL, host_res ? 1 : 0, ld) != 0;
            if (lane == ld) deg = 0;
            const Edge* A; long long off; adj_base(g, wu, A, off);
            long long r0 = wb, r1 = we;
            const bool wfull = (KIND == K_ALL) || (KIND == K_LIGHT && whost && we - wb < p.host_full);
            if (!wfull) {
                const long long k = warp_boundary(A, off, wb, we, wdu, x.hi, lane);
                if (KIND == K_HEAVY) r0 = k; else r1 = k;
            }
            for (long long e = (whost ? (r0 & ~15LL) : r0) + lane; e < r1; e += 32) {
                if (e < r0) continue;
                Edge E = load_edge(A, e - off); acc.relax++;
                if (wfull) relax_target<K_ALL>(s, x, E.v, wdu + E.w, acc);
                else       relax_target<KIND>(s, x, E.v, wdu + E.w, acc);
            }
        }
    }
    // ---------------- Tier 1: scan-based gather (Merrill et al.) ----------------
    // Remaining small adjacency ranges of the tile are concatenated with a
    // block-wide prefix sum and processed edge-parallel: perfect balance and
    // coalesced loads (consecutive threads read consecutive edges).
    if (p.tiers) {
        long long rb = 0, re = 0, aoff = 0;
        if (deg > 0) {
            const Edge* A; adj_base(g, u, A, aoff);
            if (KIND == K_ALL) { rb = beg; re = end; }
            else {
                long long k;   // first index with du + w >= hi (weights sorted ascending)
                if (deg <= 8) { k = beg; while (k < end && du + load_edge(A, k - aoff).w < x.hi) ++k; }
                else { long long lo = beg, hi2 = end;
                       while (lo < hi2) { long long mid = (lo + hi2) >> 1; if (du + load_edge(A, mid - aoff).w >= x.hi) hi2 = mid; else lo = mid + 1; }
                       k = lo; }
                if (KIND == K_LIGHT) { rb = beg; re = k; } else { rb = k; re = end; }
            }
        }
        int len = (int)(re - rb), off = 0, total = 0;
        BScan(sm.scan_tmp).ExclusiveSum(len, off, total);
        sm.g_off[tid] = off; sm.g_rb[tid] = rb - aoff; sm.g_du[tid] = du;
        __syncthreads();
        // every list left for this tier is device-resident (host-resident ones took tier 2):
        // the compact device copy in hybrid mode, the full array otherwise
        const Edge* TA = g.dpos ? g.dadj : g.adj;
        for (int k = tid; k < total; k += BLK) {
            int lo = 0, hi2 = BLK;                       // owner = last t with g_off[t] <= k
            while (lo < hi2) { int mid = (lo + hi2) >> 1; if (sm.g_off[mid] <= k) lo = mid + 1; else hi2 = mid; }
            const int t = lo - 1;
            Edge E = load_edge(TA, sm.g_rb[t] + (k - sm.g_off[t]));
            float nd = sm.g_du[t] + E.w; acc.relax++;
            relax_target<KIND>(s, x, E.v, nd, acc);
        }
        __syncthreads();
    } else if (deg > 0) {
        // ---------------- (ablation) plain thread per vertex ----------------
        const Edge* A; long long off; adj_base(g, u, A, off);
        if (KIND == K_HEAVY) {
            for (long long e = end - 1; e >= beg; --e) {
                Edge E = load_edge(A, e - off); float nd = du + E.w; acc.relax++;
                if (nd < x.hi) break;
                relax_target<K_HEAVY>(s, x, E.v, nd, acc);
            }
        } else {
            const bool full = (KIND == K_ALL) || (host_res && deg < p.host_full);
            for (long long e = beg; e < end; ++e) {
                Edge E = load_edge(A, e - off); float nd = du + E.w; acc.relax++;
                if (!full) { if (nd >= x.hi) break; relax_target<K_LIGHT>(s, x, E.v, nd, acc); }
                else relax_target<K_ALL>(s, x, E.v, nd, acc);
            }
        }
    }
}

// Far-pile split: entries -> drop (settled) / near queue / kept far pile
__device__ __forceinline__ void split_items(const DevState& s, const PassCtx& x, const int* Pin, int np,
                                            float discard, int blk, int nblk, LocalAcc& acc) {
    for (long long i = (long long)blk * BLK + threadIdx.x; i < np; i += (long long)nblk * BLK) {
        int v = __ldcg(Pin + i);
        float d = __ldcg(s.dist + v);
        if (d < discard) continue;
        if (d < x.hi_next) {
            if (atomicExch(s.qstamp + v, x.pass) != x.pass) { int p = warp_agg_inc(&x.o->qcnt); x.qout[p] = v; }
        } else {
            if (atomicExch(s.fstamp + v, x.pstamp) != x.pstamp) { int p = warp_agg_inc(&x.o->pcnt); x.pout[p] = v; }
            acc.pmin = fminf(acc.pmin, d);
        }
    }
}

// p-stepping: block 0 samples the far pile and publishes a distance quantile
__device__ void sample_quantile(const DevState& s, const Ctrl& c, const Params& p, PassOut* o) {
    __shared__ float sv[BLK];
    const int i = threadIdx.x;
    const int np = c.np; const int* P = pbuf(s, c.psel);
    float d = INF_F;
    if (np > 0) {
        long long pos = (long long)i * np / BLK;
        int v = __ldcg(P + pos); float dv = __ldcg(s.dist + v);
        d = (dv >= c.hi) ? dv : INF_F;
    }
    sv[i] = d;
    int valid = __syncthreads_count(d < INF_F);
    for (int k = 2; k <= BLK; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = i ^ j;
            if (ixj > i) { bool up = ((i & k) == 0); float a = sv[i], b = sv[ixj]; if ((a > b) == up) { sv[i] = b; sv[ixj] = a; } }
            __syncthreads();
        }
    if (i == 0 && valid > 0) {
        long long idx = (long long)valid * p.p_target / (np > 0 ? np : 1);
        if (idx >= valid) idx = valid - 1;
        o->quant_bits = f_to_bits(sv[idx]);
    }
    __syncthreads();
}

__device__ __forceinline__ void flush_acc(LocalAcc& acc, PassOut* o) {
    __shared__ unsigned long long r_relax[BLK / 32], r_upd[BLK / 32]; __shared__ float r_min[BLK / 32];
    const unsigned FULL = 0xffffffffu; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned long long a = acc.relax, b = acc.upd; float m = acc.pmin;
    for (int k = 16; k > 0; k >>= 1) {
        a += __shfl_down_sync(FULL, a, k); b += __shfl_down_sync(FULL, b, k); m = fminf(m, __shfl_down_sync(FULL, m, k));
    }
    __syncthreads();
    if (lane == 0) { r_relax[w] = a; r_upd[w] = b; r_min[w] = m; }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long A = 0, B = 0; float M = INF_F;
        for (int k = 0; k < BLK / 32; ++k) { A += r_relax[k]; B += r_upd[k]; M = fminf(M, r_min[k]); }
        if (A) atomicAdd(&o->relax, A);
        if (B) atomicAdd(&o->upd, B);
        if (M < INF_F) atomicMin(&o->pmin_bits, f_to_bits(M));
    }
}

// One pass (shared by both executors). blk/nblk: this block's index / #blocks.
template <bool PERSIST>
__device__ void run_pass(const DevGraph& g, const DevState& s, const Ctrl& c, const Params& p, int blk, int nblk) {
    __shared__ TileSmem sm;
    PassOut* o = s.out + (c.pass % 3);
    LocalAcc acc; acc.relax = 0; acc.upd = 0; acc.pmin = INF_F;
    PassCtx x;
    x.leaf = p.prune_leaves ? g.leaf : nullptr;
    x.pass = c.pass; x.epoch = c.epoch; x.hi = c.hi; x.hi_next = c.hi_next; x.o = o;
    x.qout = qbuf(s, c.qsel ^ 1);
    const int huge_t = PERSIST ? 0x7fffffff : p.huge_t;
    if (c.type == PASS_RELAX) {
        x.pout = pbuf(s, c.psel); x.pbase = c.np; x.pstamp = c.epoch;
        if (c.mode == MODE_P && blk == 0 && c.np > p.p_target) sample_quantile(s, c, p, o);
        const int* Q = qbuf(s, c.qsel);
        const int ntiles = (c.nq + BLK - 1) / BLK;
        if (p.defer_heavy) { for (int t = blk; t < ntiles; t += nblk) process_tile<K_LIGHT>(g, s, x, p, Q, c.nq, t * BLK, huge_t, c.ns, acc, sm); }
        else               { for (int t = blk; t < ntiles; t += nblk) process_tile<K_ALL>(g, s, x, p, Q, c.nq, t * BLK, huge_t, c.ns, acc, sm); }
    } else if (c.type == PASS_HEAVY_SPLIT || c.type == PASS_SPLIT) {
        x.pout = pbuf(s, c.psel ^ 1); x.pbase = 0; x.pstamp = c.epoch + 1;
        if (c.type == PASS_HEAVY_SPLIT && p.defer_heavy) {
            const int ntiles = (c.ns + BLK - 1) / BLK;
            for (int t = blk; t < ntiles; t += nblk) process_tile<K_HEAVY>(g, s, x, p, s.S, c.ns, t * BLK, huge_t, 0, acc, sm);
        }
        split_items(s, x, pbuf(s, c.psel), c.np, c.hi, blk, nblk, acc);
    }
    flush_acc(acc, o);
}

// ----------------------------------------------------------------------------
// kernels
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(BLK) k_pass(DevGraph g, DevState s, Ctrl c, Params p) {
    run_pass<false>(g, s, c, p, blockIdx.x, gridDim.x);
}

// Grid-cooperative tier for extreme hubs (wide executor).
// k_huge_prep: one warp per hub finds its light/heavy range (warp_boundary) and
// cuts it into HUGE_CH-edge chunks; k_huge: every block takes chunks from the
// shared list, so all hubs are processed concurrently and edge-balanced.
// (Before run 4 the hubs were processed one after another by the whole grid, with
// a serial binary search per hub per block: slow on R-MAT, which has hundreds.)
__global__ void k_huge_prep(DevGraph g, DevState s, Ctrl c, Params p) {
    PassOut* o = s.out + (c.pass % 3);
    const int hc = *((volatile int*)&o->hcnt);
    const bool heavy = (c.type == PASS_HEAVY_SPLIT);
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    for (int h = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; h < hc; h += nw) {   // warp-uniform
        const int u = s.huge[h]; const float du = __ldcg(s.dist + u);
        const long long b = g.row[u], e = g.row[u + 1];
        const Edge* A; long long off; adj_base(g, u, A, off);
        const bool hfull = (e - b < p.host_full) && is_host(g, u);   // short host list: relaxed whole in the light pass
        if (heavy && hfull) continue;                      // (warp-uniform)
        long long a0 = b, a1 = e;
        if ((heavy || p.defer_heavy) && !hfull) {
            const long long k = warp_boundary(A, off, b, e, du, c.hi, lane);
            if (heavy) a0 = k; else a1 = k;
        }
        const int nch = (int)((a1 - a0 + HUGE_CH - 1) / HUGE_CH);
        int base = 0;
        if (lane == 0 && nch > 0) base = atomicAdd(&o->ccnt, nch);
        base = __shfl_sync(FULL, base, 0);
        for (int j = lane; j < nch; j += 32) {
            HubChunk ch; ch.e0 = a0 + (long long)j * HUGE_CH; ch.e1 = min(a1, ch.e0 + HUGE_CH); ch.u = u; ch.du = du;
            if (base + j < s.chunk_cap) s.chunks[base + j] = ch;   // capacity is guaranteed (see init)
        }
    }
}

__global__ void __launch_bounds__(BLK) k_huge(DevGraph g, DevState s, Ctrl c, Params p) {
    PassOut* o = s.out + (c.pass % 3);
    const int nc = (int)min((long long)*((volatile int*)&o->ccnt), s.chunk_cap);
    if (nc == 0) return;
    LocalAcc acc; acc.relax = 0; acc.upd = 0; acc.pmin = INF_F;
    PassCtx x; x.leaf = p.prune_leaves ? g.leaf : nullptr;
    x.pass = c.pass; x.epoch = c.epoch; x.hi = c.hi; x.hi_next = c.hi_next; x.o = o;
    x.qout = qbuf(s, c.qsel ^ 1);
    const bool heavy = (c.type == PASS_HEAVY_SPLIT);
    if (heavy) { x.pout = pbuf(s, c.psel ^ 1); x.pbase = 0; x.pstamp = c.epoch + 1; }
    else       { x.pout = pbuf(s, c.psel); x.pbase = c.np; x.pstamp = c.epoch; }
    for (int ci = blockIdx.x; ci < nc; ci += gridDim.x) {
        const HubChunk ch = s.chunks[ci];
        const Edge* A; long long off; adj_base(g, ch.u, A, off);
        const bool chost = is_host(g, ch.u);
        const bool light = !heavy && p.defer_heavy && !(chost && __ldg(g.row + ch.u + 1) - __ldg(g.row + ch.u) < p.host_full);
        for (long long e = (chost ? (ch.e0 & ~15LL) : ch.e0) + threadIdx.x; e < ch.e1; e += BLK) {
            if (e < ch.e0) continue;
            Edge E = load_edge(A, e - off); float nd = ch.du + E.w; acc.relax++;
            if (heavy) relax_target<K_HEAVY>(s, x, E.v, nd, acc);
            else if (light) relax_target<K_LIGHT>(s, x, E.v, nd, acc);
            else relax_target<K_ALL>(s, x, E.v, nd, acc);
        }
    }
    flush_acc(acc, o);
}

__device__ __forceinline__ void load_out(const PassOut* src, PassOut& o) {
    const volatile PassOut* v = src;
    o.qcnt = v->qcnt; o.pcnt = v->pcnt; o.scnt = v->scnt; o.hcnt = v->hcnt;
    o.pmin_bits = v->pmin_bits; o.quant_bits = v->quant_bits; o.relax = v->relax; o.upd = v->upd;
}

// Persistent cooperative kernel: runs passes until done or the frontier grows
// beyond wide_on (then hands control back to the host / wide executor).
__global__ void __launch_bounds__(BLK, 4) k_persist(DevGraph g, DevState s, Ctrl* gc, Params p) {
    cg::grid_group grid = cg::this_grid();
    __shared__ Ctrl c;
    if (threadIdx.x == 0) { c = *gc; c.exit_req = 0; }
    __syncthreads();
    while (true) {
        if (blockIdx.x == 0 && threadIdx.x == 0) passout_reset(s.out[(c.pass + 1) % 3]);
        run_pass<true>(g, s, c, p, blockIdx.x, gridDim.x);
        grid.sync();
        if (threadIdx.x == 0) {
            PassOut o; load_out(s.out + (c.pass % 3), o);
            control_update(c, o, p);
            c.persist_passes++;
            if (c.type != PASS_DONE && p.allow_wide && next_pass_items(c, p) >= p.wide_on) c.exit_req = 1;
            if (blockIdx.x == 0 && s.trace) {
                int k = *s.trace_n;
                if (k < s.trace_cap) { TraceRec r; r.pass = c.pass; r.type = c.type; r.nq = c.nq; r.np = c.np; r.ns = c.ns;
                                       r.exec = 1; r.hi = c.hi; r.delta = c.delta; s.trace[k] = r; *s.trace_n = k + 1; }
            }
        }
        __syncthreads();
        if (c.type == PASS_DONE || c.exit_req) break;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *gc = c;
}

__global__ void k_reset_out(PassOut* out, int slot) {
    if (threadIdx.x == 0) { if (slot < 0) { for (int k = 0; k < 3; ++k) passout_reset(out[k]); } else passout_reset(out[slot]); }
}

__global__ void k_init_dist(float* dist, int n, int src, int* q0) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (long long)gridDim.x * blockDim.x) dist[i] = (i == src) ? 0.f : INF_F;
    if (blockIdx.x == 0 && threadIdx.x == 0 && q0) q0[0] = src;
}

// ----------------------------------------------------------------------------
// Device graph store (shared by our engine and all in-harness GPU baselines)
// ----------------------------------------------------------------------------
// Hybrid placement plan (host side; unit-tested in tests/hybrid_plan_test.cu).
struct HybridPlan {
    std::vector<uint8_t> sel;        // sel[u] = 1: u's list is copied to the GPU
    std::vector<long long> pre;      // pre[u] = device edges of lists before u (n+1)
    std::vector<unsigned> pos;       // pos[u] = pre[u] if sel[u], else NOT_DEV
    long long D = 0, dev_lists = 0, host_lists = 0;
};
inline HybridPlan hybrid_plan(const HostGraph& hg, bool id_prefix, long long cap_e) {
    const int64_t n = hg.n;
    auto deg = [&](int64_t u) { return (long long)(hg.row[u + 1] - hg.row[u]); };
    HybridPlan P; P.sel.assign((size_t)n, 0);
    if (id_prefix) {                                       // largest vertex-id prefix that fits
        int64_t lo = 0, hi = n;
        while (lo < hi) { int64_t mid = (lo + hi + 1) / 2; if ((long long)hg.row[mid] <= cap_e) lo = mid; else hi = mid - 1; }
        for (int64_t u = 0; u < lo; ++u) P.sel[u] = 1;
    } else if ((long long)hg.m <= cap_e) {
        std::fill(P.sel.begin(), P.sel.end(), 1);
    } else {                                               // shortest lists first
        const long long CAP = 1 << 21;
        std::vector<long long> cnt(CAP + 1, 0);
        for (int64_t u = 0; u < n; ++u) cnt[std::min(deg(u), CAP)]++;
        long long cum = 0, D = 0;
        for (long long d = 1; d < CAP; ++d) { if (cum + d * cnt[d] > cap_e) break; cum += d * cnt[d]; D = d; }
        long long room = cap_e - cum;
        for (int64_t u = 0; u < n; ++u) {
            const long long d = deg(u);
            if (d <= D) P.sel[u] = 1;
            else if (room >= d && (d == D + 1 || D == CAP - 1)) { P.sel[u] = 1; room -= d; }   // fill the rest
        }
        P.D = D;
    }
    P.pos.resize((size_t)n); P.pre.assign((size_t)n + 1, 0);
    for (int64_t u = 0; u < n; ++u) {
        const long long d = deg(u);
        P.pre[u + 1] = P.pre[u] + (P.sel[u] ? d : 0);
        P.pos[u] = P.sel[u] ? (unsigned)P.pre[u] : NOT_DEV;
        if (d > 0) { if (P.sel[u]) ++P.dev_lists; else ++P.host_lists; }
    }
    return P;
}
// Copies the selected lists, in order, through a staging buffer of SB edges:
// copy(dst_edge_index, src, count).
template <class CopyFn>
inline void hybrid_gather(const HostGraph& hg, const HybridPlan& P, long long SB, CopyFn copy) {
    const int64_t n = hg.n; const auto& pre = P.pre;
    auto deg = [&](int64_t u) { return (long long)(hg.row[u + 1] - hg.row[u]); };
    SB = std::max<long long>(1, std::min<long long>(SB, pre[n]));
    std::vector<Edge> stage((size_t)SB);
    int64_t v0 = 0;
    while (v0 < n) {
        int64_t lo = v0 + 1, hi = n;                       // largest v1 with pre[v1] - pre[v0] <= SB
        while (lo < hi) { int64_t mid = (lo + hi + 1) / 2; if (pre[mid] - pre[v0] <= SB) lo = mid; else hi = mid - 1; }
        const int64_t v1 = lo;
        if (pre[v1] - pre[v0] > SB) {                      // one list larger than the staging buffer
            copy(pre[v0], hg.adj + hg.row[v0], deg(v0));
            v0 = v0 + 1; continue;
        }
        #pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t u = v0; u < v1; ++u)
            if (P.sel[u] && deg(u) > 0) memcpy(stage.data() + (pre[u] - pre[v0]), hg.adj + hg.row[u], (size_t)deg(u) * sizeof(Edge));
        if (pre[v1] > pre[v0]) copy(pre[v0], stage.data(), pre[v1] - pre[v0]);
        v0 = v1;
    }
}

struct DeviceGraphStore {
    DevGraph g{}; int mode = MEM_DEVICE;
    eid_t* d_row = nullptr; Edge* d_adj = nullptr; uint8_t* d_leaf = nullptr; unsigned* d_dpos = nullptr; bool adj_managed = false;
    double dev_edge_fraction = 1.0;
    bool ok = false; std::string err;

    bool build(const HostGraph& hg, int mem_mode, double dev_budget_gb) {
        release();
        mode = mem_mode;
        g.n = (int)hg.n; g.m = hg.m;
        if (cudaMalloc(&d_row, (hg.n + 1) * sizeof(eid_t)) != cudaSuccess) { err = "OOM(row)"; cudaGetLastError(); return false; }
        CUDA_CHECK(cudaMemcpy(d_row, hg.row.data(), (hg.n + 1) * sizeof(eid_t), cudaMemcpyHostToDevice));
        g.row = d_row; g.adj = nullptr; g.dadj = nullptr; g.dpos = nullptr; g.all_host = 0; g.leaf = nullptr;
        if (hg.symmetric && cudaMalloc(&d_leaf, std::max<int64_t>(hg.n, 1)) == cudaSuccess) {   // graph preprocessing, O(n)
            std::vector<uint8_t> lf(hg.n);
            #pragma omp parallel for schedule(static)
            for (int64_t v = 0; v < hg.n; ++v) lf[v] = (hg.row[v + 1] - hg.row[v] == 1);
            CUDA_CHECK(cudaMemcpy(d_leaf, lf.data(), hg.n, cudaMemcpyHostToDevice));
            g.leaf = d_leaf;
        } else cudaGetLastError();
        const size_t bytes = (size_t)hg.m * sizeof(Edge);
        if (mode == MEM_DEVICE) {
            if (cudaMalloc(&d_adj, std::max<size_t>(bytes, 8)) != cudaSuccess) { err = "OOM"; cudaGetLastError(); release(); return false; }
            CUDA_CHECK(cudaMemcpy(d_adj, hg.adj, bytes, cudaMemcpyHostToDevice));
            g.adj = d_adj;
        } else if (mode == MEM_ZEROCOPY) {
            if (!hg.pinned) { err = "zerocopy needs pinned host graph"; release(); return false; }
            Edge* mp = nullptr; CUDA_CHECK(cudaHostGetDevicePointer((void**)&mp, hg.adj, 0));
            g.adj = mp; g.all_host = 1; dev_edge_fraction = 0.0;
        } else if (mode == MEM_UVM) {
            if (cudaMallocManaged(&d_adj, std::max<size_t>(bytes, 8)) != cudaSuccess) { err = "UVM alloc failed"; cudaGetLastError(); release(); return false; }
            adj_managed = true;
            memcpy(d_adj, hg.adj, bytes);
            int dev; cudaGetDevice(&dev);
            cudaMemAdvise(d_adj, bytes, cudaMemAdviseSetReadMostly, dev);
            g.adj = d_adj; dev_edge_fraction = -1.0;
        } else if (is_hybrid_mode(mode)) {
            if (!hg.pinned) { err = "hybrid needs pinned host graph"; release(); return false; }
            if (!build_hybrid(hg, mode, (size_t)(std::max(0.0, dev_budget_gb) * 1e9))) { release(); return false; }
        }
        ok = true; return true;
    }
    // Hybrid placement. A chosen set of adjacency lists is copied to GPU memory (compact,
    // located through dpos); every other list stays in pinned host memory and is read over
    // PCIe (zero-copy). Given a byte budget, the host transfer volume is the same whichever
    // lists are chosen, but its cost is not: a short list costs a whole PCIe request (and a
    // round trip) for a few edges, while a long list streams in full 128-byte requests.
    //   MEM_HYBRID        (default) degree-aware: the SHORTEST lists go to the GPU until the
    //                     budget is full, so the host keeps the fewest, longest lists.
    //   MEM_HYBRID_PREFIX (ablation) the largest vertex-id prefix that fits (v4 runs 1-6).
    bool build_hybrid(const HostGraph& hg, int mode, size_t budget) {
        WallTimer t;
        const int64_t n = hg.n;
        const long long cap_e = std::min<long long>((long long)(budget / sizeof(Edge)), (long long)NOT_DEV - 1);
        HybridPlan P = hybrid_plan(hg, mode == MEM_HYBRID_PREFIX, cap_e);
        const long long dev_e = P.pre[n];
        if (cudaMalloc(&d_dpos, (size_t)n * sizeof(unsigned)) != cudaSuccess) { err = "OOM(hybrid dpos)"; cudaGetLastError(); return false; }
        CUDA_CHECK(cudaMemcpy(d_dpos, P.pos.data(), (size_t)n * sizeof(unsigned), cudaMemcpyHostToDevice));
        if (dev_e > 0) {
            if (cudaMalloc(&d_adj, (size_t)dev_e * sizeof(Edge)) != cudaSuccess) { err = "OOM(hybrid dev part)"; cudaGetLastError(); return false; }
            hybrid_gather(hg, P, 1LL << 27, [&](long long dst, const Edge* src, long long cnt) {
                CUDA_CHECK(cudaMemcpy(d_adj + dst, src, (size_t)cnt * sizeof(Edge), cudaMemcpyHostToDevice)); });
        }
        const long long D = P.D, dev_lists = P.dev_lists, host_lists = P.host_lists;
        Edge* mp = nullptr; CUDA_CHECK(cudaHostGetDevicePointer((void**)&mp, hg.adj, 0));
        g.adj = mp; g.dadj = d_adj; g.dpos = d_dpos; g.all_host = 0;
        dev_edge_fraction = hg.m ? (double)dev_e / hg.m : 1.0;
        const long long host_e = (long long)hg.m - dev_e;
        if (mode == MEM_HYBRID_PREFIX)
            fprintf(stderr, "[hybrid] id-prefix placement: ");
        else
            fprintf(stderr, "[hybrid] degree-aware placement (lists of degree <= %lld on GPU): ", D);
        fprintf(stderr, "GPU %lld lists, %.1f%% of edges (%.2f GB); host %lld lists, %.2f GB, mean length %.0f  (%.0f ms)\n",
                dev_lists, 100.0 * dev_edge_fraction, dev_e * 8.0 / 1e9, host_lists, host_e * 8.0 / 1e9,
                host_lists ? (double)host_e / host_lists : 0.0, t.ms());
        return true;
    }
    void release() {
        if (d_row) cudaFree(d_row);
        if (d_adj) cudaFree(d_adj);
        if (d_leaf) cudaFree(d_leaf);
        if (d_dpos) cudaFree(d_dpos);
        d_row = nullptr; d_adj = nullptr; d_leaf = nullptr; d_dpos = nullptr; adj_managed = false; ok = false;
    }
    ~DeviceGraphStore() { release(); }
};

// ----------------------------------------------------------------------------
// Host-side driver
// ----------------------------------------------------------------------------
struct RunStats {
    double ms = 0; int passes = 0, relax_passes = 0, buckets = 0, persist_passes = 0, wide_passes = 0, persist_launches = 0;
    unsigned long long relax = 0, upd = 0; float final_delta = 0; bool ok = true; std::string err;
};

class HeteroEngine {
public:
    DevState s{}; int n = 0; long long chunk_m = 0; bool ok = false; std::string err;
    int num_sms = 0, persist_blocks = 0, per_sm_max = 0, persist_bpsm = 2; bool coop_ok = false;
    std::vector<TraceRec> trace; bool want_trace = false;
    Ctrl* d_ctrl = nullptr;

    bool init(const DevGraph& g) {
        n = g.n;
        int dev; CUDA_CHECK(cudaGetDevice(&dev));
        cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        num_sms = prop.multiProcessorCount;
        int coop = 0; cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
        int per_sm = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_persist, BLK, 0));
        per_sm_max = per_sm; persist_blocks = std::min(per_sm, persist_bpsm) * num_sms; coop_ok = coop && per_sm > 0;
        size_t N = (size_t)std::max(n, 1);
        bool good = true;
        auto A = [&](void** p, size_t b) { if (good && cudaMalloc(p, b) != cudaSuccess) { good = false; cudaGetLastError(); } };
        A((void**)&s.dist, N * 4); A((void**)&s.qstamp, N * 4); A((void**)&s.fstamp, N * 4); A((void**)&s.sstamp, N * 4);
        A((void**)&s.Q0, N * 4); A((void**)&s.Q1, N * 4); A((void**)&s.P0, N * 4); A((void**)&s.P1, N * 4);
        A((void**)&s.S, N * 4); A((void**)&s.huge, N * 4); A((void**)&s.out, 3 * sizeof(PassOut));
        // hubs in one pass are distinct vertices of degree >= huge_t >= HUGE_T_MIN, so
        // chunks <= sum(ceil(len/HUGE_CH)) <= m/HUGE_CH + m/HUGE_T_MIN
        s.chunk_cap = (long long)(g.m / HUGE_CH + g.m / HUGE_T_MIN + 64);
        chunk_m = g.m;
        A((void**)&s.chunks, (size_t)s.chunk_cap * sizeof(HubChunk));
        A((void**)&d_ctrl, sizeof(Ctrl));
        A((void**)&s.trace_n, sizeof(int));
        s.trace_cap = 1 << 20; A((void**)&s.trace, (size_t)s.trace_cap * sizeof(TraceRec));
        if (!good) { err = "OOM(state)"; release(); return false; }
        ok = true; return true;
    }
    void release() {
        void* ps[] = {s.dist, s.qstamp, s.fstamp, s.sstamp, s.Q0, s.Q1, s.P0, s.P1, s.S, s.huge, s.chunks, s.out, d_ctrl, s.trace_n, s.trace};
        for (void* p : ps) if (p) cudaFree(p);
        s = DevState{}; d_ctrl = nullptr; ok = false;
    }
    ~HeteroEngine() { release(); }
    static size_t state_bytes(int64_t n) { return (size_t)n * 4 * 10 + (1 << 20) * sizeof(TraceRec) + 4096; }

    RunStats run(const DevGraph& g, int src, Params p, bool has_huge) {
        RunStats r;
        p.n = n;
        if (!coop_ok) p.allow_persist = 0;
        persist_blocks = std::max(1, std::min(per_sm_max, persist_bpsm)) * num_sms;
        if (!has_huge || !p.tiers) p.huge_t = 0x7fffffff;
        else if (p.huge_t < HUGE_T_MIN) p.huge_t = HUGE_T_MIN;
        if (p.huge_t != 0x7fffffff && g.m > chunk_m) {   // chunk buffer sized for a smaller graph
            fprintf(stderr, "[engine] hub chunk buffer sized for m=%lld < %lld: hub tier disabled\n", chunk_m, (long long)g.m);
            p.huge_t = 0x7fffffff;
        }
        // ---- init (outside timing, like Gunrock's problem.reset()) ----
        k_init_dist<<<std::min((n + BLK - 1) / BLK, 65535), BLK>>>(s.dist, n, src, s.Q0);
        CUDA_CHECK(cudaMemset(s.qstamp, 0, (size_t)n * 4));
        CUDA_CHECK(cudaMemset(s.fstamp, 0, (size_t)n * 4));
        CUDA_CHECK(cudaMemset(s.sstamp, 0, (size_t)n * 4));
        CUDA_CHECK(cudaMemset(s.trace_n, 0, sizeof(int)));
        DevState st = s; if (!want_trace) st.trace = nullptr;
        Ctrl c; ctrl_init(c, p);
        trace.clear();
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        PassOut o;
        while (c.type != PASS_DONE) {
            if (p.allow_persist && c.type == PASS_RELAX && c.nq < p.wide_off) {
                k_reset_out<<<1, 32>>>(s.out, -1);
                CUDA_CHECK(cudaMemcpyAsync(d_ctrl, &c, sizeof(Ctrl), cudaMemcpyHostToDevice));
                void* args[] = {(void*)&g, (void*)&st, (void*)&d_ctrl, (void*)&p};
                cudaError_t le = cudaLaunchCooperativeKernel((void*)k_persist, dim3(persist_blocks), dim3(BLK), args, 0, 0);
                if (le != cudaSuccess) {
                    fprintf(stderr, "[persist] cooperative launch failed: %s -> disabling persistent mode\n", cudaGetErrorString(le));
                    cudaGetLastError(); p.allow_persist = 0; coop_ok = false; continue;
                }
                CUDA_CHECK(cudaMemcpy(&c, d_ctrl, sizeof(Ctrl), cudaMemcpyDeviceToHost));
                r.persist_launches++;
                continue;
            }
            const int slot = c.pass % 3;
            k_reset_out<<<1, 32>>>(s.out, slot);
            long long items = 1;
            if (c.type == PASS_RELAX) items = c.nq;
            else if (c.type == PASS_HEAVY_SPLIT) items = std::max<long long>(p.defer_heavy ? c.ns : 0, c.np);
            else items = c.np;
            long long grid = std::max<long long>(1, (items + BLK - 1) / BLK);
            grid = std::min<long long>(grid, 0x7fffffffLL);
            k_pass<<<(unsigned)grid, BLK>>>(g, st, c, p);
            if (p.huge_t != 0x7fffffff && (c.type == PASS_RELAX || (c.type == PASS_HEAVY_SPLIT && p.defer_heavy)))
            {
                k_huge_prep<<<num_sms * 2, BLK>>>(g, st, c, p);
                k_huge<<<num_sms * 8, BLK>>>(g, st, c, p);
            }
            CUDA_CHECK(cudaMemcpy(&o, s.out + slot, sizeof(PassOut), cudaMemcpyDeviceToHost));
            control_update(c, o, p);
            r.wide_passes++;
            if (want_trace) { TraceRec t; t.pass = c.pass; t.type = c.type; t.nq = c.nq; t.np = c.np; t.ns = c.ns; t.exec = 0; t.hi = c.hi; t.delta = c.delta; trace.push_back(t); }
        }
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) { r.ok = false; r.err = cudaGetErrorString(ce); }
        if (c.aborted) { r.ok = false; r.err = "pass limit reached (aborted)"; }
        if (want_trace) {
            int tn = 0; CUDA_CHECK(cudaMemcpy(&tn, s.trace_n, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<TraceRec> dt(tn);
            if (tn) CUDA_CHECK(cudaMemcpy(dt.data(), s.trace, tn * sizeof(TraceRec), cudaMemcpyDeviceToHost));
            trace.insert(trace.end(), dt.begin(), dt.end());
            std::sort(trace.begin(), trace.end(), [](const TraceRec& a, const TraceRec& b) { return a.pass < b.pass; });
        }
        r.ms = ms; r.passes = c.total_passes; r.relax_passes = c.relax_passes; r.buckets = c.buckets;
        r.persist_passes = c.persist_passes; r.relax = c.sum_relax; r.upd = c.sum_upd; r.final_delta = c.delta;
        return r;
    }

    void get_dist(std::vector<float>& d) {
        d.resize(n);
        CUDA_CHECK(cudaMemcpy(d.data(), s.dist, (size_t)n * 4, cudaMemcpyDeviceToHost));
    }
};
