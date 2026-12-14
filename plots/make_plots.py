#!/usr/bin/env python3
"""Poster figures + LaTeX table from Hetero-SSSP result directories.

Run locally after copying results back from the cluster:
    pip install matplotlib
    python plots/make_plots.py results/run_TAG results/ooc_TAG results/sweep_TAG  -o figs

Outputs (PNG + PDF): fig_time_<class>, fig_speedup_gunrock, fig_trace_<graph>,
fig_ablation, fig_ooc, fig_ooc_tools, fig_sweep_*, fig_baseline_sensitivity (grid runs) or
fig_speedup_fixed (common-setting runs), table_main.tex and table_speedup.tex.
Only measured rows are plotted; missing methods are simply absent.
"""
import argparse, csv, glob, math, os, statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# validated categorical palette (fixed order, never cycled)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False})
ORDER = ["roadNet-CA", "roadNet-TX", "USA-road-d.W", "USA-road-d.CTR", "USA-road-d.USA", "p2p-Gnutella31",
         "web-Google", "wiki-Talk", "soc-LiveJournal1", "com-orkut", "rmat22_ef16", "rmat23_ef16"]


def load_choices(dirs):
    """Per-graph strategy chosen by the probe (first source's log line)."""
    ch = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "log_*.txt")):
            for line in open(f, errors="ignore"):
                if line.startswith("=== ") and "leafprune=" in line:
                    g = line.split()[1]
                    ch[g] = {"leaf": "leafprune=1" in line}
                    break
    return ch


def load(dirs):
    rows, traces = [], {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*.csv")):
            b = os.path.basename(f)
            if b.startswith(("summary", "gunrock_check")):
                continue
            if b.startswith("trace_"):
                traces[b[6:-4]] = list(csv.DictReader(open(f)))
                continue
            rows += [r for r in csv.DictReader(open(f)) if r.get("method") and r.get("graph")]
    return rows, traces


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def table(rows):
    t = defaultdict(list); meta = {}
    for r in rows:
        v = num(r.get("ms_median"))
        if v is not None and r.get("method", "").startswith("Hetero") and "solve_ms=" not in (r.get("note") or ""):
            v += num(r.get("probe_ms")) or 0.0          # older CSVs: add the probe explicitly
        k = (r.get("tag"), r["graph"], r["method"], r.get("mem"))
        if v is not None:
            t[k].append(v)
        if r.get("class"):
            meta[r["graph"]] = r["class"]
    return {k: sum(v) / len(v) for k, v in t.items() if v}, meta


def is_common(T):
    """True when the fixed-parameter baselines ran with one absolute setting for all graphs (run 6+)."""
    return any("(D=" in k[2] for k in T)


def best(T, g, prefix):
    c = [(v, k[2]) for k, v in T.items() if k[0] == "incore" and k[1] == g and k[2].startswith(prefix) and k[3] == "device"]
    return min(c) if c else (None, None)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def short(g):
    return g.replace("_ef16", "").replace("soc-LiveJournal1", "LiveJournal").replace("USA-road-d.USA", "USA-road").replace("USA-road-d.", "USA-")


def fig_time(T, meta, out):
    graphs = sorted({k[1] for k in T if k[0] == "incore"}, key=lambda x: ORDER.index(x) if x in ORDER else 99)
    for cls, title in [("ROAD", "Road networks (large diameter)"), ("SOCIAL", "Social / web / synthetic (small diameter)")]:
        gs = [g for g in graphs if meta.get(g) == cls]
        if not gs:
            continue
        series = []
        for g in gs:
            other = min([v for v in [T.get(("incore", g, "GPU-BF", "device")), best(T, g, "NearFar")[0],
                                     best(T, g, "DeltaStar")[0], best(T, g, "PStep")[0]] if v] or [None])
            series.append((T.get(("incore", g, "Hetero-SSSP", "device")), T.get(("incore", g, "Gunrock", "device")),
                           other, T.get(("incore", g, "Dijkstra-CPU", "cpu"))))
        names = ["Hetero-SSSP (ours)", "Gunrock",
                 ("Best other GPU method (BF, \u0394=1/2, p=2^16/2^20)" if is_common(T) else "Best other GPU stepping (tuned)"),
                 "Dijkstra (CPU)"]
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(gs)), 4.2))
        w = 0.2
        for i, nm in enumerate(names):
            xs = [j + (i - 1.5) * w for j in range(len(gs))]
            ys = [s[i] if s[i] else 0 for s in series]
            ax.bar(xs, ys, w, color=C[i], edgecolor="white", linewidth=1.0, label=nm)
        for j, s in enumerate(series):
            if s[0] and s[1]:
                ax.annotate(f"{s[1] / s[0]:.1f}x", (j - 1.5 * w, s[0]), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, color=TXT)
        ax.set_yscale("log"); ax.set_ylabel("Time (ms, log scale)")
        ax.set_xticks(range(len(gs))); ax.set_xticklabels([short(g) for g in gs], rotation=20, ha="right")
        ax.set_title(title + "  -  label = speedup over Gunrock", color=TXT, fontsize=12, loc="left")
        ax.legend(ncol=2, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.25))
        save(fig, out, f"fig_time_{cls.lower()}")


def fig_speedup(T, out):
    gs = [g for g in ORDER if T.get(("incore", g, "Hetero-SSSP", "device")) and T.get(("incore", g, "Gunrock", "device"))]
    gs += sorted({k[1] for k in T if k[0] == "incore" and k[1] not in ORDER and T.get(("incore", k[1], "Gunrock", "device"))})
    if not gs:
        return
    sp = [T[("incore", g, "Gunrock", "device")] / T[("incore", g, "Hetero-SSSP", "device")] for g in gs]
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(gs)), 3.6))
    ax.bar(range(len(gs)), sp, 0.6, color=C[0], edgecolor="white")
    ax.axhline(1.0, color=TXT2, lw=1, ls="--")
    for j, v in enumerate(sp):
        ax.annotate(f"{v:.2f}x", (j, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=TXT)
    ax.set_xticks(range(len(gs))); ax.set_xticklabels([short(g) for g in gs], rotation=25, ha="right")
    ax.set_ylabel("Speedup over Gunrock")
    gm = math.exp(sum(math.log(x) for x in sp) / len(sp))
    ax.set_title(f"Hetero-SSSP vs Gunrock (geo-mean {gm:.2f}x)", color=TXT, fontsize=12, loc="left")
    save(fig, out, "fig_speedup_gunrock")


def fig_traces(traces, out):
    for g, tr in traces.items():
        if not tr:
            continue
        p = [int(r["pass"]) for r in tr]; nq = [max(1, int(r["nq"])) for r in tr]
        ex = [r["exec"] for r in tr]; dl = [num(r["delta"]) for r in tr]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
        for e, col, lab in [("persist", C[0], "persistent kernel (LATE / narrow)"), ("wide", C[1], "wide BSP launches (EARLY / wide)")]:
            xs = [p[i] for i in range(len(p)) if ex[i] == e]; ys = [nq[i] for i in range(len(p)) if ex[i] == e]
            if xs:
                a1.scatter(xs, ys, s=8, color=col, label=lab, linewidths=0)
        a1.set_yscale("log"); a1.set_ylabel("Near-queue size")
        a1.set_title(f"{short(g)}: frontier per pass and executor", color=TXT, fontsize=12, loc="left")
        fig.legend(fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        a2.plot(p, dl, color=C[2], lw=2); a2.set_ylabel("window\nwidth"); a2.set_xlabel("Pass")
        save(fig, out, f"fig_trace_{g}")


def fig_ablation(T, meta, out, choices=None):
    choices = choices or {}
    # "choice reversed": run the strategy the probe did NOT pick for this graph
    defer_rev = lambda g: "Hetero-forceDefer" if meta.get(g) == "ROAD" else "Hetero-noDefer"
    leaf_rev = lambda g: "Hetero-noLeaf" if choices.get(g, {}).get("leaf") else "Hetero-forceLeaf"
    abl = [("Hetero-noPersist", "no persistent kernel"), ("Hetero-noWide", "no wide executor"),
           ("Hetero-noTier", "no 3-tier dispatch"), ("Hetero-fixedDelta", "fixed \u0394 (no adaptation)"),
           (defer_rev, "deferral choice reversed"), (leaf_rev, "leaf-pruning choice reversed"),
           ("Hetero-PMode", "p-stepping windows instead of \u0394")]
    res = {}
    for cls in ("ROAD", "SOCIAL"):
        for m, lab in abl:
            r = []
            for g in meta:
                if meta[g] != cls:
                    continue
                mm = m(g) if callable(m) else m
                a, b = T.get(("incore", g, mm, "device")), T.get(("incore", g, "Hetero-SSSP", "device"))
                if a and b:
                    r.append(a / b)
            if r:
                res[(cls, lab)] = math.exp(sum(math.log(x) for x in r) / len(r))
    if not res:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); w = 0.38
    for i, cls in enumerate(("ROAD", "SOCIAL")):
        ys = [res.get((cls, lab), 0) for _, lab in abl]
        pos = [j + (i - 0.5) * w for j in range(len(abl))]
        ax.barh(pos, ys, w, color=C[i], edgecolor="white", label=("road graphs" if cls == "ROAD" else "social / web / R-MAT graphs"))
        for y, v in zip(pos, ys):
            if v:
                ax.text(v + 0.05, y, f"{v:.2f}\u00d7", va="center", fontsize=8, color=TXT)
    ax.axvline(1.0, color=TXT2, lw=1, ls="--")
    ax.set_yticks(range(len(abl))); ax.set_yticklabels([lab for _, lab in abl]); ax.invert_yaxis()
    ax.set_xlim(0, max(res.values()) * 1.15)
    ax.set_xlabel("Slowdown vs full Hetero-SSSP (geo-mean; >1 = the component helps)")
    ax.legend(fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.14))
    save(fig, out, "fig_ablation")


def fig_ooc(T, out):
    ks = [k for k in T if k[0] == "ooc" and k[2] == "Hetero-SSSP"]
    if not ks:
        return
    gs = sorted({k[1] for k in ks}); mems = ["device", "hybrid", "zerocopy", "uvm"]
    names = {"device": "all in GPU memory", "hybrid": "hybrid GPU+host (ours)", "zerocopy": "zero-copy (EMOGI-style)", "uvm": "Unified Memory"}
    fig, ax = plt.subplots(figsize=(7, 3.8)); w = 0.2
    for i, me in enumerate(mems):
        ys = [T.get(("ooc", g, "Hetero-SSSP", me), 0) for g in gs]
        ax.bar([j + (i - 1.5) * w for j in range(len(gs))], ys, w, color=C[i], edgecolor="white", label=names[me])
        for j, y in enumerate(ys):
            x = j + (i - 1.5) * w
            if not y:
                ax.text(x, 0.03, "exceeds 24 GB", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=8, color=TXT2, rotation=90)
            elif j == len(gs) - 1:
                ax.text(x, y * 1.15, (f"{y / 1000:.1f} s" if y < 1e5 else f"{y / 60000:.0f} min"), ha="center",
                        va="bottom", fontsize=8, color=TXT)
    ax.set_yscale("log"); ax.set_ylabel("Time (ms, log scale)")
    ax.set_xticks(range(len(gs))); ax.set_xticklabels([short(g) for g in gs])
    ax.set_title("Graphs beyond GPU memory: memory strategies (same algorithm)", color=TXT, fontsize=12, loc="left")
    ax.legend(fontsize=9, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, out, "fig_ooc")


def fig_sweep(rows, out):
    sw = [r for r in rows if r.get("tag", "").startswith(("dk", "p")) and num(r.get("ms_median"))]
    if not sw:
        return
    for prefix, xlabel, meth, fname in [("dk", "starting \u0394 factor k   (\u03940 = k \u00b7 mean weight / avg degree)", None, "fig_sweep_delta"),
                                        ("p", "p-stepping bucket size p", "Hetero-SSSP", "fig_sweep_p")]:
        d = defaultdict(lambda: defaultdict(list))
        for r in sw:
            t = r["tag"]
            if not t.startswith(prefix) or (prefix == "p" and t.startswith("parlo")):
                continue
            try:
                x = float(t[len(prefix):])
            except ValueError:
                continue
            if meth and r["method"] != meth:
                continue
            d[(r["graph"], r["method"])][x].append(float(r["ms_median"]))
        if not d:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for i, (key, pts) in enumerate(sorted(d.items())[:6]):
            xs = sorted(pts); ys = [statistics.mean(pts[x]) for x in xs]
            lab = {"Hetero-SSSP": "adaptive \u0394 (ours)", "Hetero-fixedDelta": "same start, \u0394 kept fixed"}.get(key[1], key[1])
            ax.plot(xs, ys, "-o", color=C[i], lw=2, ms=5, label=f"{short(key[0])}: {lab}")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Time (ms)")
        ax.legend(fontsize=8)
        save(fig, out, fname)


def fig_speedup_fixed(T, out):
    """Common-setting mode: Hetero-SSSP speedup over Gunrock and over each fixed-parameter baseline,
    every baseline at the one setting (of the ones run) that suits it best over all graphs."""
    graphs = [g for g in ORDER if T.get(("incore", g, "Hetero-SSSP", "device"))]
    if not graphs:
        return
    he = {g: T[("incore", g, "Hetero-SSSP", "device")] for g in graphs}
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    series = []
    for fam, name in [("NearFar", "\u0394-stepping"), ("DeltaStar", "\u0394*-stepping"), ("PStep", "p-stepping")]:
        sets = sorted({m for (t, g, m, me) in T if t == "incore" and m.startswith(fam) and me == "device"})
        cand = []
        for m in sets:
            r = [T.get(("incore", g, m, "device")) for g in graphs]
            if all(r):
                cand.append((gm([x / he[g] for x, g in zip(r, graphs)]), m))
        if cand:
            m = min(cand)[1]
            lab = m[m.find("(") + 1:-1].replace("D=", "\u0394=").replace("p=65536", "p=2^16").replace("p=1048576", "p=2^20")
            series.append((f"{name} ({lab})", [T[("incore", g, m, "device")] / he[g] for g in graphs]))
    if all(T.get(("incore", g, "Gunrock", "device")) for g in graphs):
        series.insert(0, ("Gunrock", [T[("incore", g, "Gunrock", "device")] / he[g] for g in graphs]))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(max(7, 0.95 * len(graphs)), 3.9))
    w = 0.8 / len(series)
    for i, (nm, ys) in enumerate(series):
        xs = [j + (i - (len(series) - 1) / 2) * w for j in range(len(graphs))]
        ax.bar(xs, [y - 1 for y in ys], w, bottom=1, color=C[(i + 1) % len(C)], edgecolor="white", linewidth=1.0,
               label=f"{nm}: geo-mean {gm(ys):.2f}x")
    lo = min(min(ys) for _, ys in series)
    ax.set_ylim(min(0.8, lo * 0.85), max(max(ys) for _, ys in series) * 1.25)
    ax.axhline(1.0, color=TXT, lw=1.2, ls="--")
    ax.set_yscale("log", base=2)
    ax.set_ylabel("Hetero-SSSP speedup (x)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xticks(range(len(graphs))); ax.set_xticklabels([short(g) for g in graphs], rotation=25, ha="right")
    ax.xaxis.grid(False)
    ax.set_title("Speedup over baselines run with one setting for every graph (no per-graph tuning)", color=TXT, fontsize=11, loc="left")
    ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.3))
    save(fig, out, "fig_speedup_fixed")


def fig_ooc_tools(T, rows, out):
    """Hetero-SSSP vs the original EMOGI / Subway / HyTGraph code on R-MAT graphs beyond GPU memory."""
    gs = sorted({k[1] for k in T if k[0] == "ooct"} | {r["graph"] for r in rows if r.get("tag") == "ooct"},
                key=lambda g: (len(g), g))
    if not gs:
        return
    sysl = [("Hetero-SSSP", "hybrid", "Hetero-SSSP (ours, hybrid)"), ("EMOGI", "zerocopy", "EMOGI (VLDB'21)"),
            ("Subway", "hybrid", "Subway (EuroSys'20)"), ("HyTGraph", "hybrid", "HyTGraph (ICDE'23)")]
    fail = {(r["graph"], r["method"]): (r.get("note") or "") for r in rows if r.get("tag") == "ooct" and not num(r.get("ms_median"))}
    fig, ax = plt.subplots(figsize=(7.2, 3.9)); w = 0.2
    for i, (m, me, nm) in enumerate(sysl):
        for j, g in enumerate(gs):
            x = j + (i - 1.5) * w
            y = T.get(("ooct", g, m, me))
            if y:
                ax.bar(x, y, w, color=C[i], edgecolor="white", label=nm if j == 0 or not ax.get_legend_handles_labels()[1].count(nm) else None)
                ax.text(x, y * 1.12, (f"{y / 1000:.1f} s" if y >= 10000 else f"{y / 1000:.2f} s" if y >= 1000 else f"{y:.0f} ms"),
                        ha="center", va="bottom", fontsize=7, color=TXT)
            else:
                why = fail.get((g, m), "not run")
                why = "timeout" if "timeout" in why else ("32-bit ids" if "32bit" in why else ("failed" if why else "not run"))
                ax.text(x, 0.03, why, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=TXT2, rotation=90)
    for j, g in enumerate(gs):
        ours = T.get(("ooct", g, "Hetero-SSSP", "hybrid"))
        oth = [T.get(("ooct", g, m, me)) for m, me, _ in sysl[1:]]
        oth = [v for v in oth if v]
        if ours and oth:
            ax.text(j, 1.0, f"{min(oth) / ours:.1f}x vs best", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=9, color=TXT)
    h, l = ax.get_legend_handles_labels()
    if not h:
        plt.close(fig); return
    vals = [T[k] for k in T if k[0] == "ooct" and T[k]]
    ax.set_yscale("log"); ax.set_ylabel("Time (log scale)")
    ax.set_ylim(min(vals) / 4, max(vals) * 2.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g} s" if v >= 1000 else f"{v:g} ms"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(gs))); ax.set_xticklabels([short(g) for g in gs])
    ax.xaxis.grid(False)
    ax.set_title("Out-of-GPU-memory SSSP systems (same graph, weights, source)", color=TXT, fontsize=11, loc="left", pad=16)
    ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, out, "fig_ooc_tools")


def fig_ooc_ablation(T, out, g="rmat27_ef16"):
    """Out-of-core design ablation on the graph that does not fit: placement x host-list rule."""
    pls = [("hybrid", "Degree-aware\n(ours)"), ("hybrid-prefix", "Vertex-id prefix"), ("zerocopy", "All in host\n(zero-copy)")]
    rules = [("Hetero-SSSP", "Ours: whole if < 512 edges, else split"), ("Hetero-hostSplit", "Always split light/heavy"),
             ("Hetero-hostWhole", "Always read whole")]
    if not T.get(("ooct", g, "Hetero-SSSP", "hybrid")) or not T.get(("ooct", g, "Hetero-hostSplit", "hybrid")):
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.8)); w = 0.26
    for i, (m, nm) in enumerate(rules):
        for j, (me, _) in enumerate(pls):
            y = T.get(("ooct", g, m, me))
            if not y: continue
            x = j + (i - 1) * w
            ax.bar(x, y / 1000, w, color=C[[0, 3, 6][i]], edgecolor="white", linewidth=1.0, label=nm if j == 0 else None, zorder=3)
            ax.text(x, y / 1000 + 0.06, f"{y / 1000:.2f}", ha="center", va="bottom", fontsize=7.5, color=TXT)
    for m, me, nm, ls in [("HyTGraph", "hybrid", "HyTGraph (ICDE'23)", "--"), ("EMOGI", "zerocopy", "EMOGI (VLDB'21)", ":")]:
        y = T.get(("ooct", g, m, me))
        if y:
            ax.axhline(y / 1000, color=TXT2, lw=1.2, ls=ls, zorder=1)
            ax.text(-0.42, y / 1000 + 0.05, f"{nm}: {y / 1000:.2f} s", ha="left", va="bottom", fontsize=8, color=TXT2)
    ax.set_xticks(range(len(pls))); ax.set_xticklabels([p[1] for p in pls])
    ax.set_ylabel("Time (s)"); ax.set_xlabel("Which adjacency lists stay in host memory (GPU holds 50% of edges)")
    ax.set_title(f"rmat27 (4.2 B edges, 34 GB): placement x how host lists are read", color=TXT, fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False)
    ax.set_ylim(0, max(v for k, v in T.items() if k[0] == "ooct" and k[1] == g and k[2].startswith("Hetero")) / 1000 * 1.12)
    ax.xaxis.grid(False)
    save(fig, out, "fig_ooc_ablation")


def latex_ooc_table(T, out):
    gs = sorted({k[1] for k in T if k[0] == "ooct"}, key=lambda g: (len(g), g))
    if not gs:
        return
    cols = [("Hetero-SSSP", "hybrid"), ("EMOGI", "zerocopy"), ("Subway", "hybrid"), ("HyTGraph", "hybrid")]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"\textbf{Graph} & \textbf{Edges} & \textbf{Hetero-SSSP} & \textbf{EMOGI} & \textbf{Subway} & \textbf{HyTGraph} & \textbf{Speedup}\\",
             r" & & (ours, hybrid) & VLDB'21 & EuroSys'20 & ICDE'23 & vs best\\", r"\midrule"]
    edges = {"rmat25_ef16": "1.05 B", "rmat26_ef16": "2.10 B", "rmat27_ef16": "4.22 B"}
    for g in gs:
        v = [T.get(("ooct", g, m, me)) for m, me in cols]
        if not v[0]: continue
        best = min(x for x in v[1:] if x) if any(v[1:]) else None
        f = lambda x: (f"{x / 1000:.2f} s" if x >= 1000 else f"{x:.0f} ms") if x else "--"
        lines.append(f"{short(g)} & {edges.get(g, '')} & \\textbf{{{f(v[0])}}} & {f(v[1])} & {f(v[2])} & {f(v[3])} & "
                     + (f"{best / v[0]:.2f}$\\times$" if best else "--") + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table_ooc.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_ooc.tex")


def fig_baseline_sensitivity(T, out):
    """Fixed-parameter baselines over their Delta grid, relative to Hetero-SSSP (no tuning)."""
    import re
    if is_common(T):
        return fig_speedup_fixed(T, out)
    graphs = [g for g in ["roadNet-CA", "USA-road-d.USA", "soc-LiveJournal1", "com-orkut", "wiki-Talk", "rmat23_ef16"]
              if T.get(("incore", g, "Hetero-SSSP", "device"))]
    if not graphs:
        return
    fams = [("NearFar-Delta", "\u0394-stepping (fixed \u0394)"), ("DeltaStar", "\u0394*-stepping (fixed \u0394)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        for i, g in enumerate(graphs):
            pts = []
            for (t, gg, m, me), v in T.items():
                if t == "incore" and gg == g and me == "device" and m.startswith(fam + "("):
                    k = re.search(r"\(([0-9.]+)w\)", m)
                    if k:
                        pts.append((float(k.group(1)), v / T[("incore", g, "Hetero-SSSP", "device")]))
            if pts:
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[i], lw=2, ms=4, label=short(g))
        ax.axhline(1.0, color=TXT, lw=1.5, ls="--")
        ax.text(32, 0.97, "Hetero-SSSP = 1 (no tuning)", fontsize=8, color=TXT, ha="right", va="top")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("fixed \u0394 = k \u00b7 mean edge weight,  k"); ax.set_title(title, color=TXT, fontsize=11, loc="left")
    axes[0].set_ylabel("time / Hetero-SSSP time")
    axes[1].legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, out, "fig_baseline_sensitivity")


def latex_speedup_table(T, out):
    """Geo-mean speedup of Hetero-SSSP: oracle (best per graph) and one-setting-for-all views."""
    import re
    graphs = [g for g in ORDER if T.get(("incore", g, "Hetero-SSSP", "device"))]
    he = {g: T[("incore", g, "Hetero-SSSP", "device")] for g in graphs}
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    col1 = r"\textbf{better of the 2 settings, per graph}" if is_common(T) else r"\textbf{best setting per graph}"
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"\textbf{Baseline} & " + col1 + r" & \textbf{one setting for all graphs} & \textbf{graphs faster}\\", r"\midrule"]
    for fam, name in [("NearFar", r"$\Delta$-stepping"), ("DeltaStar", r"$\Delta^*$-stepping"), ("PStep", "$p$-stepping")]:
        sets = sorted({m for (t, g, m, me) in T if t == "incore" and m.startswith(fam) and me == "device"})
        oracle = gm([min(T[("incore", g, m, "device")] for m in sets if T.get(("incore", g, m, "device"))) and
                     min(T[("incore", g, m, "device")] for m in sets if T.get(("incore", g, m, "device"))) / he[g] for g in graphs])
        best1 = None
        for m in sets:
            r = [T.get(("incore", g, m, "device")) for g in graphs]
            if all(r):
                v = gm([x / he[g] for x, g in zip(r, graphs)])
                if best1 is None or v < best1[0]:
                    best1 = (v, m, sum(x > he[g] for x, g in zip(r, graphs)))
        if best1:
            setting = best1[1][best1[1].find("(") + 1:-1].replace("D=", r"$\Delta$=").replace("p=65536", r"$p$=$2^{16}$").replace("p=1048576", r"$p$=$2^{20}$").replace("w", r"$\bar w$")
            lines.append(f"{name} & {oracle:.2f}$\\times$ & {best1[0]:.2f}$\\times$ ({setting}) & {best1[2]}/{len(graphs)}\\\\")
    for m, name in [("GPU-BF", "GPU Bellman-Ford"), ("Gunrock", "Gunrock v2.0"), ("Dijkstra-CPU", "Dijkstra (CPU)")]:
        mem = "cpu" if m == "Dijkstra-CPU" else "device"
        r = [(T.get(("incore", g, m, mem)), g) for g in graphs]
        r = [(x, g) for x, g in r if x]
        if r:
            lines.append(f"{name} & \\multicolumn{{2}}{{c}}{{{gm([x / he[g] for x, g in r]):.2f}$\\times$}} & {sum(x > he[g] for x, g in r)}/{len(r)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table_speedup.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_speedup.tex")


def latex_table(T, meta, out):
    graphs = [g for g in ORDER if T.get(("incore", g, "Hetero-SSSP", "device"))]
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"\textbf{Graph} & \textbf{Dijkstra} & \textbf{Best stepping} & \textbf{Gunrock} & \textbf{Hetero-SSSP} & \textbf{vs Gunrock}\\", r"\midrule"]
    for g in graphs:
        he = T.get(("incore", g, "Hetero-SSSP", "device")); gr = T.get(("incore", g, "Gunrock", "device"))
        dj = T.get(("incore", g, "Dijkstra-CPU", "cpu"))
        oth = min([v for v in [T.get(("incore", g, "GPU-BF", "device")), best(T, g, "NearFar")[0], best(T, g, "DeltaStar")[0], best(T, g, "PStep")[0]] if v] or [None])
        f = lambda v: "---" if v is None else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
        sp = f"{gr / he:.2f}$\\times$" if (gr and he) else "---"
        lines.append(f"{g} & {f(dj)} & {f(oth)} & {f(gr)} & \\textbf{{{f(he)}}} & {sp}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table_main.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_main.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, traces = load(a.dirs)
    T, meta = table(rows)
    fig_time(T, meta, a.out); fig_speedup(T, a.out); fig_traces(traces, a.out)
    fig_ablation(T, meta, a.out, load_choices(a.dirs)); fig_ooc(T, a.out); fig_sweep(rows, a.out)
    fig_baseline_sensitivity(T, a.out); fig_ooc_tools(T, rows, a.out); fig_ooc_ablation(T, a.out); latex_ooc_table(T, a.out)
    latex_table(T, meta, a.out); latex_speedup_table(T, a.out)


if __name__ == "__main__":
    main()
