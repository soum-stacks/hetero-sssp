// Implementation of ext_api.hpp on top of hetero_sssp's own loaders (graph.hpp).
#include "ooc_common.hpp"
#include "ext_api.hpp"

static_assert(sizeof(ExtEdge) == sizeof(Edge), "ExtEdge must match Edge");

bool ext_load(const char* spec, uint64_t seed, float wscale, const char* srcin, int nsrc,
              const char* cache_dir, ExtCSR* out) {
    HostGraph* g = new HostGraph();
    std::string gname;
    if (!ooc_load_graph(spec, *g, gname, seed, false, cache_dir ? cache_dir : "")) { delete g; return false; }
    if (wscale > 0) quantize_weights(*g, wscale);
    std::vector<vid_t> s = ooc_sources(*g, srcin ? srcin : "", nsrc, seed);
    out->n = g->n; out->m = g->m;
    out->row = g->row.data();
    out->adj = reinterpret_cast<const ExtEdge*>(g->adj);
    out->sources.assign(s.begin(), s.end());
    out->name = gname;
    out->handle = g;
    return true;
}

void ext_release(ExtCSR* e) {
    if (e->handle) delete static_cast<HostGraph*>(e->handle);
    e->handle = nullptr; e->row = nullptr; e->adj = nullptr;
}
