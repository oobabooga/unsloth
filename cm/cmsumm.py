#!/usr/bin/env python3
"""Summarize cmbench rows.jsonl: per arm and scenario, median (min..max) of launch-aggregate prompt / decode tok/s,
peak VRAM / RSS, engagement counts, crashes, greedy text sha agreement with the reference arm.
usage: cmsumm.py rows.jsonl [--ref ARM] [--aa ARM_A,ARM_B] [--vs BASE:HEAD ...]
A/A: relative difference of the two copies' medians and their pooled min..max spread; a head-vs-base delta is called only when
|delta| > max(A/A median gap, base half-range) and the ranges do not overlap."""
import json, statistics as st, sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
arg = sys.argv[2:]
ref = arg[arg.index("--ref") + 1] if "--ref" in arg else rows[0]["arm"]
aa = arg[arg.index("--aa") + 1].split(",") if "--aa" in arg else None
vs = [arg[i + 1].split(":") for i, x in enumerate(arg) if x == "--vs"]


def agg(ts, k, n):
    tot = sum(t[n] or 0 for t in ts); tm = sum((t[n] or 0) / t[k] for t in ts if t[k])
    return tot / tm if tm else None


per = defaultdict(lambda: defaultdict(list)); meta = defaultdict(lambda: defaultdict(list)); shas = defaultdict(lambda: defaultdict(set))
for r in rows:
    if r["round"] < 0:
        continue
    a = r["arm"]
    meta[a]["vram"].append(r["vram_peak_mib"]); meta[a]["rss"].append(r["rss_peak_mib"]); meta[a]["load"].append(r["load_s"])
    hf = r.get("hard_faults") if r.get("hard_faults") is not None else r.get("sys_pages_input")
    if hf is not None:
        meta[a]["hf"].append(hf)
    meta[a]["err"].append(bool(r.get("error")) or r.get("crash")); meta[a]["eng"].append(r.get("engage", {}))
    by = defaultdict(list)
    for t in r["turns"]:
        by[t["sc"]].append(t); shas[a][(t["sc"], t["turn"])].add(t["sha"])
    for sc, ts in by.items():
        if len(ts) < (3 if sc == "chat" else 4):
            continue
        per[a][sc + "_pp"].append(agg(ts, "pp", "n_p")); per[a][sc + "_tg"].append(agg(ts, "tg", "n_g"))
        per[a][sc + "_tg0"].append(ts[0]["tg"])


def fmt(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return "%.1f (%.1f..%.1f) n%d" % (st.median(v), min(v), max(v), len(v))


arms = list(dict.fromkeys(r["arm"] for r in rows))
keys = sorted({k for a in arms for k in per[a]})
print("| arm | " + " | ".join(keys) + " | VRAM peak MiB | RSS/WS peak MiB | hard faults (Linux majflt; Win pages input) | load s | errors | engage | text == " + ref + " |")
print("|---" * (len(keys) + 8) + "|")
for a in arms:
    same = all(shas[a][k] == shas[ref][k] for k in shas[ref]) if a != ref else True
    uniq = all(len(v) == 1 for v in shas[a].values())
    eng = {}
    for e in meta[a]["eng"]:
        for k, v in e.items():
            eng[k] = min(eng.get(k, 10 ** 9), v)
    print("| %s | %s | %s | %s | %s | %s | %d/%d | %s | %s%s |" % (a, " | ".join(fmt(per[a][k]) for k in keys),
          fmt(meta[a]["vram"]), fmt(meta[a]["rss"]), fmt(meta[a]["hf"]), fmt(meta[a]["load"]), sum(meta[a]["err"]), len(meta[a]["err"]),
          eng, "yes" if same else "NO", "" if uniq else " (varies within arm)"))


def med(a, k):
    v = [x for x in per[a][k] if x is not None]
    return (st.median(v), min(v), max(v)) if v else None


if aa:
    print("\nA/A %s vs %s:" % tuple(aa))
    for k in keys:
        x, y = med(aa[0], k), med(aa[1], k)
        if x and y:
            print("  %s gap %.2f%%, pooled range %.1f..%.1f" % (k, 100 * (y[0] - x[0]) / x[0], min(x[1], y[1]), max(x[2], y[2])))
for b, h in vs:
    print("\n%s -> %s:" % (b, h))
    for k in keys:
        x, y = med(b, k), med(h, k)
        if not (x and y):
            continue
        d = 100 * (y[0] - x[0]) / x[0]
        noise = 100 * (x[2] - x[1]) / 2 / x[0]
        if aa:
            p, q = med(aa[0], k), med(aa[1], k)
            if p and q:
                noise = max(noise, abs(100 * (q[0] - p[0]) / p[0]))
        overlap = not (y[1] > x[2] or y[2] < x[1])
        verdict = "no result" if abs(d) <= noise or overlap else ("FASTER" if d > 0 else "SLOWER")
        print("  %-10s %8.1f -> %8.1f  %+6.1f%%  noise %.1f%%  %s" % (k, x[0], y[0], d, noise, verdict))
