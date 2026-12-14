// =============================================================================
// Hetero-SSSP v4 -- common definitions
// =============================================================================
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif

typedef int32_t   vid_t;   // vertex id  (up to 2^31-1 vertices)
typedef int64_t   eid_t;   // edge index (64-bit: graphs with > 2^31 edges)

// Adjacency entry: destination + weight interleaved -> one 8-byte load per edge
struct
#ifdef __CUDACC__
__align__(8)
#endif
Edge {
    vid_t v;
    float w;
};

#define INF_F  FLT_MAX

#ifdef __CUDACC__
#define CUDA_CHECK(call) do {                                                  \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__,    \
                cudaGetErrorString(_e), #call);                                \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
} while (0)
#endif

struct WallTimer {
    std::chrono::high_resolution_clock::time_point t0;
    WallTimer() { reset(); }
    void reset() { t0 = std::chrono::high_resolution_clock::now(); }
    double ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0).count();
    }
};

// 64-bit mixing hash (splitmix64 finalizer)
HD inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Deterministic symmetric edge weight in [0.1, 1.0): w(u,v) == w(v,u).
// Same function is used for every tool (ours, baselines, Gunrock export), so
// all methods see bit-identical weights.
inline float edge_weight(vid_t a, vid_t b, uint64_t seed) {
    uint64_t lo = (uint64_t)(uint32_t)std::min(a, b);
    uint64_t hi = (uint64_t)(uint32_t)std::max(a, b);
    uint64_t h  = mix64((lo << 32) ^ hi ^ mix64(seed));
    float u = (float)(h >> 40) * (1.0f / 16777216.0f);   // 24-bit uniform [0,1)
    return 0.1f + 0.9f * u;
}
