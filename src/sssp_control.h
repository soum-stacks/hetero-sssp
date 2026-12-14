// =============================================================================
// Hetero-SSSP v4 -- control state machine (shared by host & device)
//
// The solver is a sequence of PASSES.  Every pass is one data-parallel sweep
// over a work list, followed by one control update.  The control update is a
// pure, deterministic function of (Ctrl, PassOut, Params), so it can run
//   * on the host           (wide/BSP executor: one kernel launch per pass), or
//   * replicated in every thread block of a persistent cooperative kernel
//     (one grid.sync() per pass, no host round trip).
//
// Algorithm (bucketed stepping with light/heavy deferral):
//   bucket window [lo, hi):
//     RELAX       : process near queue Q; relax only edges with d[u]+w < hi
//                   (adjacency is weight-sorted -> early break). Improved
//                   targets go back to Q. Every processed vertex is recorded
//                   once per bucket in the settled list S.
//     HEAVY_SPLIT : bucket complete -> every vertex with d < hi is final.
//                   Relax the deferred (heavy) edges d[u]+w >= hi of S ONCE,
//                   and split the far pile P against the next window
//                   [hi, hi_next): -> Q (near) or P' (far, kept).
//     SPLIT       : window was empty -> jump to min(P) (empty-bucket skip).
//   Window width:  Delta-mode : hi_next = hi + Delta  (Delta adapted on-line)
//                  p-mode     : hi_next = quantile of P so that ~p vertices
//                               fall in the next bucket (p-stepping); once
//                               |P| <= p, the window opens to +inf.
// =============================================================================
#pragma once
#include "common.cuh"

enum PassType : int { PASS_RELAX = 0, PASS_HEAVY_SPLIT = 1, PASS_SPLIT = 2, PASS_DONE = 3 };
enum WinMode  : int { MODE_DELTA = 0, MODE_P = 1 };

// Per-pass accumulators (3 rotating slots in device memory).
struct PassOut {
    int qcnt;              // pushes into output near queue
    int pcnt;              // appends into far pile (RELAX: appended to current P; *SPLIT: size of new P)
    int scnt;              // appends into settled list
    int hcnt;              // huge-degree vertices deferred to the grid-cooperative kernel
    int ccnt;              // edge chunks of those vertices (filled by k_huge_prep)
    unsigned int pmin_bits;   // min distance among far-pile pushes / kept entries (float bits)
    unsigned int quant_bits;  // p-mode: sampled quantile of P (float bits), 0 = invalid
    unsigned long long relax; // edges scanned
    unsigned long long upd;   // successful distance updates
};

HD inline void passout_reset(PassOut& o) {
    o.qcnt = o.pcnt = o.scnt = o.hcnt = o.ccnt = 0;
    o.pmin_bits = 0x7f7fffffu;   // FLT_MAX bits
    o.quant_bits = 0u;
    o.relax = o.upd = 0ULL;
}

HD inline float bits_to_f(unsigned int b) { union { unsigned int u; float f; } x; x.u = b; return x.f; }
HD inline unsigned int f_to_bits(float f) { union { unsigned int u; float f; } x; x.f = f; return x.u; }

struct Params {
    // window control
    float delta0, delta_min, delta_max;
    int   mode;            // MODE_DELTA / MODE_P
    int   adapt;           // adapt Delta at bucket boundaries
    int   p_target;        // p-stepping bucket size
    int   par_lo;          // want >= par_lo vertices per relax pass (parallelism)
    float red_hi;          // redundancy (re-processing) tolerance
    float grow, shrink;
    // kernels
    int   defer_heavy;     // light/heavy split on/off (ablation)
    int   prune_leaves;    // degree-1 vertices are finalised but never queued (symmetric graphs)
    int   tiers;           // 1 = thread/warp/block dispatch, 0 = thread-per-vertex only (ablation)
    int   warp_t, block_t; // tier thresholds (degree)
    int   huge_t;          // grid-cooperative tier threshold (wide executor only)
    // executor switching (phase-adaptive hybrid execution)
    int   allow_persist, allow_wide;
    int   wide_on, wide_off;  // |Q| hysteresis thresholds
    int   host_full;       // host-resident (PCIe) lists shorter than this are relaxed whole in the light pass
    int   n;
};

struct Ctrl {
    int   pass;            // global pass id (also the near-queue dedup stamp)
    int   type;            // PassType of the NEXT pass to run
    int   qsel, psel;      // active buffers
    int   nq, np, ns;      // sizes: near queue, far pile, settled list
    int   epoch;           // bucket epoch (far-pile / settled dedup stamps)
    int   mode;
    int   exit_req;        // persistent kernel: hand control back to host (wide)
    int   aborted;         // safety stop (pass limit hit) -> result flagged as failed
    float lo, hi, hi_next, delta, pmin;
    // bucket statistics (for adaptation)
    long long bucket_work; int bucket_passes;
    // global statistics
    int   buckets, relax_passes, total_passes, persist_passes;
    unsigned long long sum_relax, sum_upd;
};

HD inline float next_hi(float h, float w) {
    if (w >= 1e30f) return INF_F;
    float r = h + w;
    if (!(r > h)) {   // precision stall -> smallest representable step
        r = h * 1.0000005f + 1e-30f;
        if (!(r > h)) r = INF_F;
    }
    return r;
}

HD inline void ctrl_init(Ctrl& c, const Params& p) {
    c.pass = 1; c.type = PASS_RELAX; c.qsel = 0; c.psel = 0;
    c.nq = 1; c.np = 0; c.ns = 0; c.epoch = 1; c.mode = p.mode; c.exit_req = 0; c.aborted = 0;
    c.lo = 0.f; c.delta = p.delta0; c.hi = next_hi(0.f, p.delta0); c.hi_next = c.hi; c.pmin = INF_F;
    c.bucket_work = 0; c.bucket_passes = 0;
    c.buckets = 0; c.relax_passes = 0; c.total_passes = 0; c.persist_passes = 0;
    c.sum_relax = 0ULL; c.sum_upd = 0ULL;
}

HD inline void adapt_delta(Ctrl& c, const Params& p) {
    if (!p.adapt || c.mode != MODE_DELTA) return;
    float settled = (float)(c.ns > 0 ? c.ns : 1);
    float red = (float)c.bucket_work / settled;                               // re-processing factor
    float par = (float)c.bucket_work / (float)(c.bucket_passes > 0 ? c.bucket_passes : 1);
    if (red > p.red_hi)        c.delta *= p.shrink;   // too much redundant work -> tighten
    else if (par < p.par_lo)   c.delta *= p.grow;     // GPU under-filled      -> widen
    if (c.delta < p.delta_min) c.delta = p.delta_min;
    if (c.delta > p.delta_max) c.delta = p.delta_max;
}

HD inline float choose_width(Ctrl& c, const Params& p, const PassOut& o) {
    if (c.mode == MODE_P) {
        if (c.np <= p.p_target) return 1e31f;                 // tail: open window
        if (o.quant_bits != 0u) {
            float q = bits_to_f(o.quant_bits);
            if (q > c.hi) { c.delta = q - c.hi; return c.delta; }
        }
        return c.delta;
    }
    return c.delta;
}

// Work-list size that decides wide vs persistent execution for the next pass.
// Split passes count too: a heavy split over millions of settled vertices
// (social graphs, end of the big bucket) must run on the full wide grid with
// the grid-cooperative hub tier, not on the persistent kernel's few blocks.
HD inline long long next_pass_items(const Ctrl& c, const Params& p) {
    if (c.type == PASS_RELAX) return c.nq;
    if (c.type == PASS_HEAVY_SPLIT) return (p.defer_heavy && c.ns > c.np) ? c.ns : c.np;
    if (c.type == PASS_SPLIT) return c.np;
    return 0;
}

// The single control update, executed after every pass.
HD inline void control_update(Ctrl& c, const PassOut& o, const Params& p) {
    c.sum_relax += o.relax; c.sum_upd += o.upd; c.total_passes++;
    switch (c.type) {
    case PASS_RELAX: {
        c.relax_passes++;
        c.bucket_work += c.nq; c.bucket_passes++;
        c.ns += o.scnt;
        c.np += o.pcnt;                                         // no-defer ablation appends to P
        if (o.pcnt > 0) { float pm = bits_to_f(o.pmin_bits); if (pm < c.pmin) c.pmin = pm; }
        if (o.qcnt > 0) { c.nq = o.qcnt; c.qsel ^= 1; c.type = PASS_RELAX; break; }
        // ---- bucket [lo,hi) finished ----
        adapt_delta(c, p);
        float w = choose_width(c, p, o);
        c.hi_next = next_hi(c.hi, w);
        c.nq = 0;
        c.type = PASS_HEAVY_SPLIT;
        break;
    }
    case PASS_HEAVY_SPLIT:
    case PASS_SPLIT: {
        c.ns = 0;
        c.np = o.pcnt; c.psel ^= 1; c.epoch++;
        c.pmin = (o.pcnt > 0) ? bits_to_f(o.pmin_bits) : INF_F;
        c.lo = c.hi; c.hi = c.hi_next;
        c.buckets++; c.bucket_work = 0; c.bucket_passes = 0;
        if (o.qcnt > 0) { c.nq = o.qcnt; c.qsel ^= 1; c.type = PASS_RELAX; }
        else if (c.np > 0) {
            // empty window -> jump to (a lower bound of) the smallest far distance
            float lo = c.pmin > c.hi ? c.pmin : c.hi;
            float w = (c.mode == MODE_P && c.np <= p.p_target) ? 1e31f : c.delta;
            c.hi_next = next_hi(lo, w);
            c.type = PASS_SPLIT;
        } else {
            c.type = PASS_DONE;
        }
        break;
    }
    default: break;
    }
    c.pass++;
    if (c.total_passes >= 100000000 && c.type != PASS_DONE) { c.type = PASS_DONE; c.aborted = 1; }   // never hang a job
}
