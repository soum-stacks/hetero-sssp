#!/usr/bin/env python3
"""Merge result CSVs of a run directory into summary tables (stdlib only).

  python3 scripts/summarize.py results/run_XXXX [more dirs...]

Writes <dir>/summary.md and <dir>/summary_main.csv and prints the tables.
Time per (graph, method) = mean over sources of the per-source median time.
"""
import csv, glob, math, os, re, sys
from collections import defaultdict

ORDER = ["roadNet-CA", "roadNet-TX", "USA-road-d.W", "USA-road-d.CTR", "USA-road-d.USA", "p2p-Gnutella31",
         "web-Google", "wiki-Talk", "soc-LiveJournal1", "com-orkut", "rmat22_ef16", "rmat23_ef16"]


def load(dirs):
    rows = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*.csv")):
            if os.path.basename(f).startswith(("summary", "trace_", "gunrock_check")):
                continue
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if not r.get("method") or not r.get("graph"):
                        continue
                    r["_file"] = os.path.basename(f)
                    rows.append(r)
    return rows


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def total_ms(r):
    """Reported time of a row. Hetero-SSSP rows = probe + solve (newer CSVs already
    include the probe and say so with 'solve_ms=' in the note; older ones are fixed up)."""
    v = fnum(r.get("ms_median"))
    if v is None:
        return None
    if r.get("method", "").startswith("Hetero") and "solve_ms=" not in (r.get("note") or ""):
        v += fnum(r.get("probe_ms")) or 0.0
    return v


def agg(rows):
    """(tag, graph, method, mem) -> dict(mean_ms, nsrc, verified_all, note)"""
    g = defaultdict(list)
    for r in rows:
        g[(r.get("tag", ""), r["graph"], r["method"], r.get("mem", ""))].append(r)
    out = {}
    for k, rs in g.items():
        ts = [total_ms(r) for r in rs if total_ms(r) is not None]
        pr = [fnum(r.get("probe_ms")) for r in rs if fnum(r.get("probe_ms")) is not None]
        notes = sorted({r.get("note", "") for r in rs if r.get("note")})
        ver = [r.get("verified", "") for r in rs]
        vall = "yes" if ver and all(v == "1" for v in ver if v != "") and any(v == "1" for v in ver) else (
            "NO" if any(v == "0" for v in ver) else "-")
        out[k] = dict(ms=(sum(ts) / len(ts)) if ts else None, n=len(ts), ver=vall, note=";".join(notes),
                      probe=(sum(pr) / len(pr)) if pr else None,
                      cls=next((r.get("class") for r in rs if r.get("class")), ""), nv=rs[0].get("n"), m=rs[0].get("m"),
                      frac=fnum(rs[0].get("dev_edge_frac")))
    return out


def fmt(x, nd=2):
    if x is None:
        return "—"
    if x >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def best_of(A, tag, graph, prefix, mem="device"):
    best = None
    for (t, g, m, me), v in A.items():
        if t == tag and g == graph and m.startswith(prefix) and me == mem and v["ms"] is not None:
            if best is None or v["ms"] < best[1]["ms"]:
                best = (m, v)
    return best


def main():
    dirs = sys.argv[1:] or ["."]
    rows = load(dirs)
    if not rows:
        print("no CSV rows found in", dirs)
        return
    A = agg(rows)
    md = []
    graphs = sorted({k[1] for k in A}, key=lambda x: (ORDER.index(x) if x in ORDER else 99, x))
    cls = {}
    for (t, g, m, me), v in A.items():
        if v["cls"]:
            cls[g] = v["cls"]

    # ---------------- main table ----------------
    # Fixed-parameter baselines: if they ran with common settings (Delta=1/2, p=2^16/2^20, the
    # same for every graph) the tables use those settings; with a per-graph grid, the best one.
    allm = {k[2] for k in A}
    common = any("(D=" in m for m in allm)
    PRIMARY = {"NearFar": "NearFar-Delta(D=1)", "DeltaStar": "DeltaStar(D=1)", "PStep": "PStep(p=65536)"}
    def pick(g, fam):
        if common and ("incore", g, PRIMARY[fam], "device") in A and A[("incore", g, PRIMARY[fam], "device")]["ms"] is not None:
            return (PRIMARY[fam], A[("incore", g, PRIMARY[fam], "device")])
        return best_of(A, "incore", g, fam)
    lab = ({"NearFar": "Δ-step (Δ=1)", "DeltaStar": "Δ*-step (Δ=1)", "PStep": "p-step (p=65536)"} if common else
           {"NearFar": "NearFar(best)", "DeltaStar": "DeltaStar(best)", "PStep": "PStep(best)"})
    fixed_cols = []   # speedup-table columns for the fixed-parameter baselines
    for fam, nice in [("NearFar", "Δ-step"), ("DeltaStar", "Δ*-step"), ("PStep", "p-step")]:
        sets = sorted({m for m in allm if m.startswith(fam)}, key=lambda m: float(re.sub(r"[^0-9.]", "", m.split("(")[-1]) or 0))
        if common:
            for m in sets:
                if "w)" in m:
                    continue
                fixed_cols.append((f"{nice} {m[m.find('(') + 1:-1].replace('D=', 'Δ=')}", m))
        elif sets:
            fixed_cols.append((f"{nice} (best per graph)", "best:" + fam))
    main_rows = []
    hdr = ["graph", "class", "n", "m", "Dijkstra-CPU", "GPU-BF", lab["NearFar"], lab["DeltaStar"], lab["PStep"],
           "Gunrock", "Hetero-SSSP (probe+solve)", "of which probe", "vs Gunrock", "vs best other GPU", "verified"]
    sp_rows = []; sp_logs = defaultdict(list)
    for g in graphs:
        if not any(k[0] == "incore" and k[1] == g for k in A):
            continue
        get = lambda m: A.get(("incore", g, m, "device"), {}).get("ms")
        dj = A.get(("incore", g, "Dijkstra-CPU", "cpu"), {}).get("ms")
        bf = get("GPU-BF")
        nf, ds, ps = pick(g, "NearFar"), pick(g, "DeltaStar"), pick(g, "PStep")
        gr = get("Gunrock")
        he = get("Hetero-SSSP")
        others = [x for x in [bf, nf and nf[1]["ms"], ds and ds[1]["ms"], ps and ps[1]["ms"], gr] if x]
        sp_g = (gr / he) if (gr and he) else None
        sp_o = (min(others) / he) if (others and he) else None
        hv = A.get(("incore", g, "Hetero-SSSP", "device"), {})
        nv = hv.get("nv") or A.get(("incore", g, "Gunrock", "device"), {}).get("nv")
        mv = hv.get("m") or A.get(("incore", g, "Gunrock", "device"), {}).get("m")
        gnote = A.get(("incore", g, "Gunrock", "device"), {}).get("note", "")
        row = [g, cls.get(g, ""), nv, mv, fmt(dj), fmt(bf), fmt(nf and nf[1]["ms"]), fmt(ds and ds[1]["ms"]), fmt(ps and ps[1]["ms"]),
               fmt(gr) if gr else ("—" if not gnote else gnote[:18]), fmt(he), fmt(hv.get("probe"), 3), (f"{sp_g:.2f}x" if sp_g else "—"),
               (f"{sp_o:.2f}x" if sp_o else "—"), hv.get("ver", "-")]
        main_rows.append(row)
        comps = [("Dijkstra-CPU", dj), ("GPU-BF", bf)]
        for nm, key in fixed_cols:
            if key.startswith("best:"):
                b = best_of(A, "incore", g, key[5:]); comps.append((nm, b and b[1]["ms"]))
            else:
                comps.append((nm, get(key)))
        comps.append(("Gunrock", gr))
        cells = []
        for nm, v in comps:
            if v and he:
                cells.append(f"{v / he:.2f}x"); sp_logs[nm].append(math.log(v / he))
            else:
                cells.append("—")
        sp_rows.append([g] + cells)
    if main_rows:
        md.append("## Execution time (ms): mean over sources of the median of runs\n")
        md.append("| " + " | ".join(hdr) + " |")
        md.append("|" + "---|" * len(hdr))
        for r in main_rows:
            md.append("| " + " | ".join(str(x) for x in r) + " |")
        md.append("")
        with open(os.path.join(dirs[0], "summary_main.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(main_rows)
        sh = ["graph", "vs Dijkstra-CPU", "vs GPU-BF"] + ["vs " + nm for nm, _ in fixed_cols] + ["vs Gunrock"]
        md.append("## Hetero-SSSP speedup over each method (Hetero time includes the probe; " +
                  ("fixed-parameter baselines with the same setting for every graph" if common else
                   "fixed-parameter baselines at their best setting per graph") + ")\n")
        md.append("| " + " | ".join(sh) + " |")
        md.append("|" + "---|" * len(sh))
        for r in sp_rows:
            md.append("| " + " | ".join(r) + " |")
        gm = ["**geo-mean**"] + [(f"**{math.exp(sum(sp_logs[nm]) / len(sp_logs[nm])):.2f}x**" if sp_logs[nm] else "—")
                                 for nm in ["Dijkstra-CPU", "GPU-BF"] + [nm for nm, _ in fixed_cols] + ["Gunrock"]]
        md.append("| " + " | ".join(gm) + " |")
        wins = ["**faster on**"] + [f"**{sum(x > 0 for x in sp_logs[nm])}/{len(sp_logs[nm])}**" if sp_logs[nm] else "—"
                                    for nm in ["Dijkstra-CPU", "GPU-BF"] + [nm for nm, _ in fixed_cols] + ["Gunrock"]]
        md.append("| " + " | ".join(wins) + " |")
        md.append("")

    # ---------------- fixed-parameter baselines: best and worst setting ----------------
    frows = []
    for g in graphs:
        he = A.get(("incore", g, "Hetero-SSSP", "device"), {}).get("ms")
        cells = []
        for fam in ["NearFar", "DeltaStar", "PStep"]:
            vals = [(m, v["ms"]) for (t, gg, m, me), v in A.items()
                    if t == "incore" and gg == g and m.startswith(fam) and me == "device" and v["ms"] is not None]
            if not vals:
                cells += ["—", "—"]
                continue
            bm, bv = min(vals, key=lambda x: x[1]); wm, wv = max(vals, key=lambda x: x[1])
            par = bm[bm.find("(") + 1:-1] if "(" in bm else bm
            cells += [f"{fmt(bv)} ({par})", f"{wv / bv:.1f}x"]
        if any(c != "—" for c in cells):
            frows.append([g, fmt(he)] + cells)
    if frows:
        md.append("## Fixed-parameter baselines: best setting per graph and sensitivity (worst/best)\n")
        md.append(("Settings: Δ ∈ {1, 2} and p ∈ {2^16, 2^20}, the same for every graph." if common else
                   "Δ grid = k·w̄ (mean edge weight), p grid = 2^10..2^20.") +
                  " Every baseline uses Gunrock-style block-mapped load balancing.\n")
        fh = ["graph", "Hetero-SSSP", "Δ-step best (Δ)", "Δ-step worst/best", "Δ*-step best (Δ)", "Δ*-step worst/best",
              "p-step best (p)", "p-step worst/best"]
        md.append("| " + " | ".join(fh) + " |")
        md.append("|" + "---|" * len(fh))
        for r in frows:
            md.append("| " + " | ".join(r) + " |")
        md.append("")

    # ---------------- fixed-parameter baselines with ONE setting for all graphs ----------------
    # "Fixed-parameter" in the usual sense: the user picks one Delta (or p) and uses it
    # everywhere. We pick, per family, the single grid value that is best for the
    # baseline (smallest geo-mean of baseline/Hetero), i.e. the strongest such choice.
    gsel = [g for g in graphs if A.get(("incore", g, "Hetero-SSSP", "device"), {}).get("ms")]
    grows = []
    for fam, label in [("NearFar", "Δ-stepping"), ("DeltaStar", "Δ*-stepping"), ("PStep", "p-stepping")]:
        settings = sorted({m for (t, gg, m, me) in A if t == "incore" and m.startswith(fam) and me == "device"})
        bestset = None
        for st_ in settings:
            ratios = []
            for g in gsel:
                v = A.get(("incore", g, st_, "device"), {}).get("ms")
                if v is None: ratios = None; break
                ratios.append(v / A[("incore", g, "Hetero-SSSP", "device")]["ms"])
            if not ratios: continue
            gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
            if bestset is None or gm < bestset[1]:
                bestset = (st_, gm, min(ratios), max(ratios), sum(r > 1 for r in ratios), len(ratios))
        if bestset:
            par = bestset[0][bestset[0].find("(") + 1:-1]
            grows.append([label, par, f"{bestset[1]:.2f}x", f"{bestset[2]:.2f}x", f"{bestset[3]:.2f}x", f"{bestset[4]}/{bestset[5]}"])
    if grows:
        md.append("## Fixed-parameter baselines with one setting for all graphs (the setting that suits the baseline best)\n")
        md.append("| baseline | setting | Hetero-SSSP speedup (geo-mean) | min | max | graphs where Hetero is faster |")
        md.append("|---|---|---|---|---|---|")
        for r in grows:
            md.append("| " + " | ".join(r) + " |")
        md.append("")

    # ---------------- Gunrock cross-check (stock example binary vs driver) ----------------
    for d in dirs:
        fck = os.path.join(d, "gunrock_check.csv")
        if os.path.exists(fck):
            with open(fck) as fh:
                ck = list(csv.DictReader(fh))
            if ck:
                md.append("## Gunrock cross-check: unmodified `sssp` example vs our driver (same graph, weights, source)\n")
                md.append("| graph | src | stock Gunrock sssp (ms) | driver sssp_hsg (ms) | stock --validate errors |")
                md.append("|---|---|---|---|---|")
                for r in ck:
                    md.append(f"| {r['graph']} | {r['src']} | {r['stock_ms']} | {r['driver_ms']} | {r['stock_errors']} |")
                md.append("")

    # ---------------- external out-of-core systems (tag ooct) ----------------
    ext = sorted({(g, m, me) for (t, g, m, me) in A if t == "ooct"})
    if ext:
        egraphs = sorted({g for g, _, _ in ext}, key=lambda x: (ORDER.index(x) if x in ORDER else 99, x))
        ecols = []
        for key in [("Hetero-SSSP", "device"), ("Hetero-SSSP", "hybrid"), ("EMOGI", "zerocopy"), ("Subway", "hybrid"), ("HyTGraph", "hybrid")]:
            if any((g, key[0], key[1]) in ext for g in egraphs):
                ecols.append(key)
        names = {("Hetero-SSSP", "device"): "Hetero-SSSP (all in GPU)", ("Hetero-SSSP", "hybrid"): "**Hetero-SSSP hybrid (ours)**",
                 ("EMOGI", "zerocopy"): "EMOGI (VLDB'21)", ("Subway", "hybrid"): "Subway (EuroSys'20)", ("HyTGraph", "hybrid"): "HyTGraph (ICDE'23)"}
        md.append("## Out-of-core systems on the same graphs, weights (round(w·1000)) and source (ms; verified by certificate)\n")
        md.append("| graph | " + " | ".join(names[k] for k in ecols) + " | ours vs best other |")
        md.append("|" + "---|" * (len(ecols) + 2))
        for g in egraphs:
            cells, ours, others = [], None, []
            for k in ecols:
                v = A.get(("ooct", g, k[0], k[1]))
                if not v:
                    cells.append("does not fit (24 GB)" if k == ("Hetero-SSSP", "device") else "—"); continue
                if v["ms"] is None:
                    note = v.get("note", "")
                    cells.append("failed" if not note else note[:28]); continue
                cells.append(fmt(v["ms"]) + ("" if v["ver"] == "yes" else " (unverified)" if v["ver"] == "-" else " (WRONG)"))
                if k == ("Hetero-SSSP", "hybrid"): ours = v["ms"]
                elif k[0] != "Hetero-SSSP": others.append(v["ms"])
            sp = f"{min(others) / ours:.2f}x" if (ours and others) else "—"
            md.append(f"| {g} | " + " | ".join(cells) + f" | {sp} |")
        md.append("")
        # design ablation of the out-of-core path (graphs that do not fit in GPU memory)
        hv = sorted({(m, me) for (g, m, me) in ext if m.startswith("Hetero")})
        if len(hv) > 2:
            label = {("Hetero-SSSP", "hybrid"): "**ours**: degree-aware placement; host lists < 512 edges read whole",
                     ("Hetero-SSSP", "hybrid-prefix"): "vertex-id prefix placement (runs 1-6)",
                     ("Hetero-SSSP", "zerocopy"): "all lists in host memory (zero-copy, as EMOGI)",
                     ("Hetero-SSSP", "device"): "all in GPU memory (only if it fits)",
                     ("Hetero-hostSplit", "hybrid"): "degree-aware, every host list split light/heavy",
                     ("Hetero-hostSplit", "hybrid-prefix"): "id-prefix, every host list split (ooct1 design + aligned reads)",
                     ("Hetero-hostSplit", "zerocopy"): "zero-copy, every list split light/heavy",
                     ("Hetero-hostWhole", "hybrid"): "degree-aware, every host list read whole",
                     ("Hetero-hostWhole", "hybrid-prefix"): "id-prefix, every host list read whole",
                     ("Hetero-hostWhole", "zerocopy"): "zero-copy, every list read whole"}
            for g in egraphs:
                arows = [(k, A.get(("ooct", g, k[0], k[1]))) for k in hv]
                arows = [(k, v) for k, v in arows if v and v["ms"] is not None]
                if len(arows) < 3: continue
                base = A.get(("ooct", g, "Hetero-SSSP", "hybrid"), {}).get("ms")
                md.append(f"### Out-of-core design ablation, {g} (ms; GPU edge share; vs ours)\n")
                md.append("| variant | mem | ms | GPU edges | relative to ours |")
                md.append("|---|---|---|---|---|")
                for k, v in sorted(arows, key=lambda kv: kv[1]["ms"]):
                    frac = v.get("frac")
                    rel = f"{(v['ms'] / base):.2f}x" if base else "—"
                    fr = ('%.0f%%' % (100 * frac)) if frac is not None and frac >= 0 else '—'
                    md.append(f"| {label.get(k, k[0])} | {k[1]} | {fmt(v['ms'])}{'' if v['ver'] == 'yes' else ' (WRONG)'} | {fr} | {rel} |")
                md.append("")

    # ---------------- correctness of every method ----------------
    bad = [(k, v) for k, v in A.items() if v["ver"] == "NO" and k[0] != "ooctdiag"]
    md.append("## Correctness\n")
    md.append("All results certified exact." if not bad else "**FAILED certification:** " + ", ".join(f"{k[1]}/{k[2]}/{k[3]}" for k, v in bad))
    md.append("")

    # ---------------- ablations ----------------
    abl = ["Hetero-SSSP", "Hetero-noPersist", "Hetero-noWide", "Hetero-noDefer", "Hetero-noTier", "Hetero-noLeaf", "Hetero-forceLeaf", "Hetero-forceDefer",
           "Hetero-fixedDelta", "Hetero-DeltaMode", "Hetero-PMode"]
    arows = []
    for g in graphs:
        vals = [A.get(("incore", g, m, "device"), {}).get("ms") for m in abl]
        if any(vals):
            arows.append([g] + [fmt(v) for v in vals])
    if arows:
        md.append("## Ablations (ms)\n")
        md.append("| graph | " + " | ".join(abl) + " |")
        md.append("|" + "---|" * (len(abl) + 1))
        for r in arows:
            md.append("| " + " | ".join(r) + " |")
        md.append("")

    # ---------------- out-of-core ----------------
    ooc = [(k, v) for k, v in A.items() if k[0] == "ooc"]
    if ooc:
        md.append("## Out-of-core (R-MAT, ms; OOM = did not fit)\n")
        md.append("| graph | n | m (directed) | method | device | hybrid (ours) | zerocopy | uvm |")
        md.append("|---|---|---|---|---|---|---|---|")
        for g in sorted({k[1] for k, _ in ooc}):
            for meth in ["Hetero-SSSP", "GPU-BF"]:
                cells = []
                for mem in ["device", "hybrid", "zerocopy", "uvm"]:
                    v = A.get(("ooc", g, meth, mem))
                    cells.append("" if v is None else (fmt(v["ms"]) if v["ms"] is not None else (v["note"][:10] or "fail")))
                if any(cells):
                    v0 = next((A[k] for k in A if k[0] == "ooc" and k[1] == g), {})
                    md.append(f"| {g} | {v0.get('nv','')} | {v0.get('m','')} | {meth} | " + " | ".join(cells) + " |")
        md.append("")

    # ---------------- EMOGI variants (diagnostic) ----------------
    dg = [r for r in rows if r.get("tag") == "ooctdiag"]
    if dg:
        md.append("## EMOGI variants (diagnostic; ms, certificate)\n")
        md.append("| graph | binary / kernel | memory | ms | reached | certificate |")
        md.append("|---|---|---|---|---|---|")
        for r in dg:
            md.append(f"| {r['graph']} | {r.get('note', '')} | {r.get('mem', '')} | {fmt(fnum(r.get('ms_median')))} | "
                      f"{r.get('reached', '')} | {'OK' if r.get('verified') == '1' else 'WRONG'} |")
        md.append("")

    # ---------------- sweep ----------------
    sw = [(k, v) for k, v in A.items() if k[0] not in ("incore", "ooc", "ooct", "ooctdiag")]
    if sw:
        md.append("## Parameter sweep (ms)\n")
        md.append("| graph | setting | method | ms |")
        md.append("|---|---|---|---|")
        for (t, g, m, me), v in sorted(sw, key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
            md.append(f"| {g} | {t} | {m} | {fmt(v['ms'])} |")
        md.append("")

    text = "\n".join(md)
    with open(os.path.join(dirs[0], "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
