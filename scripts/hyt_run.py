#!/usr/bin/env python3
"""Run HyTGraph's (unmodified algorithm) hybrid_sssp on a hetero_sssp graph spec and
append its result to a hetero_sssp-format CSV.

  hyt_run.py BIN GRAPH SRC CSV [--runs R] [--wscale S] [--timeout SEC] [--tag T] [-- extra HyTGraph flags]

Each run is a separate process (HyTGraph loads, builds and binds the graph per
process); its own "Total time" (the convergence loop, loading and InitGraph
excluded, as HyTGraph reports it) is recorded. The patched sample prints
"HSG_CERT OK|WRONG" from hetero_sssp's optimality certificate.
"""
import os, re, subprocess, sys, statistics

HDR = ("tag,graph,n,m,class,method,mem,src,runs,ms_median,ms_min,ms_mean,probe_ms,passes,relax_passes,buckets,"
       "persist_passes,wide_passes,persist_launches,edges_relaxed,updates,reached,verified,mteps,param,final_delta,"
       "mode,dev_edge_frac,note")


def main():
    a = sys.argv[1:]
    extra = []
    if "--" in a:
        i = a.index("--"); extra = a[i + 1:]; a = a[:i]
    binp, graph, src, csvp = a[:4]
    opts = dict(zip(a[4::2], a[5::2]))
    runs = int(opts.get("--runs", 2)); wscale = opts.get("--wscale", "1000")
    tmo = int(opts.get("--timeout", 1800)); tag = opts.get("--tag", "ooct")
    env = dict(os.environ, HSG_WSCALE=wscale)
    times, verified, reached, n, m, gname, notes = [], -1, 0, 0, 0, graph, []
    for r in range(runs):
        cmd = [binp, "-graphfile", graph, "-format", "hsg", "-source_node", str(src)] + extra
        print("+", " ".join(cmd), flush=True)
        try:
            p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=tmo, universal_newlines=True)
            out = p.stdout
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            notes.append(f"timeout>{tmo}s")
            print(out[-3000:]); break
        print("\n".join(l for l in out.splitlines() if re.search(r"hsg:|Total time|Kernel time|rounds|HSG_CERT|rror|Max iter", l)), flush=True)
        mm = re.search(r"hsg: (\S+) n=(\d+) m=(\d+)", out)
        if mm:
            gname, n, m = mm.group(1), int(mm.group(2)), int(mm.group(3))
        t = re.search(r"Total time: ([0-9.eE+-]+)", out)
        c = re.search(r"HSG_CERT (OK|WRONG) reached=(\d+)", out)
        if p.returncode != 0 or not t:
            notes.append(f"exit{p.returncode}"); print(out[-3000:]); break
        times.append(float(t.group(1)))
        if c and verified < 0:
            verified = 1 if c.group(1) == "OK" else 0; reached = int(c.group(2))
    fresh = not os.path.exists(csvp)
    with open(csvp, "a") as f:
        if fresh:
            f.write(HDR + "\n")
        note = "HyTGraph-ICDE23-hybrid_sssp" + (";" + ";".join(notes) if notes else "")
        if times:
            f.write(f"{tag},{gname},{n},{m},SOCIAL,HyTGraph,hybrid,{src},{len(times)},{statistics.median(times):.4f},"
                    f"{min(times):.4f},{statistics.mean(times):.4f},0,0,0,0,0,0,0,0,0,{reached},{verified},0,0,0,external,0,{note}\n")
        else:
            f.write(f"{tag},{gname},{n},{m},SOCIAL,HyTGraph,hybrid,{src},0,,,,0,0,0,0,0,0,0,0,0,0,,0,0,0,external,0,{note}\n")
    print(f"HyTGraph {gname}: times {times} verified={verified}")


if __name__ == "__main__":
    main()
