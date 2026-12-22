#!/usr/bin/env python3
"""r305 qbench summary DIR: decode / prefill medians per arm and scenario vs S and vs P264, per-round pairs, drafted-step normalised decode, text identity, engagement."""
import collections, glob, json, os, re, statistics as st, sys
O = sys.argv[1]; rows = [json.loads(l) for l in open(os.path.join(O, "rows.jsonl"))]
SC = ["d0", "chat", "d16k", "d64k"]; D = collections.defaultdict(lambda: collections.defaultdict(list)); bad = [r for r in rows if r.get("status") not in ("ok", "peak")]
for r in rows:
    if r.get("status") == "ok": D[(r["arm"], r["scen"])][r["round"]].append(r)
arms = [a for a in ("S", "S_aa", "P264", "KR", "BOTH") if any(k[0] == a for k in D)]
def steps(r):  # target decode steps/s: tokens minus accepted drafts, over the decode time
    return r["dec"] * (r["n"] - (r.get("draft_acc") or 0)) / max(1, r["n"])
def val(a, s, m):
    f = {"dec": lambda r: r["dec"], "steps": steps, "pp": lambda r: r["n_prompt"] / r["ttft"]}[m]
    return {rd: st.mean(f(x) for x in v if x.get("dec")) for rd, v in D[(a, s)].items()}
print("rows ok %d bad %d %s" % (sum(r.get("status") == "ok" for r in rows), len(bad), bad[:2]))
for m in ("dec", "steps", "pp"):
    for a in arms:
        out = []
        for s in SC:
            v = val(a, s, m)
            if not v: continue
            def rel(b):
                w = val(b, s, m); p = [100 * (v[r] / w[r] - 1) for r in sorted(v) if r in w]
                return "%+.2f%% %s" % (st.median(p), [round(x, 2) for x in p]) if p else "-"
            out.append("%s %.1f vsS %s vsP264 %s" % (s, st.median(v.values()), rel("S"), rel("P264")))
        print("%-5s %-5s " % (m, a) + " | ".join(out))
for a in arms:
    same = n = 0; acc = []; df = collections.Counter()
    for s in SC:
        for rd, v in D[(a, s)].items():
            for i, x in enumerate(v):
                acc.append(((x.get("draft_acc") or 0), (x.get("draft_n") or 0)))
                w = D[("S", s)].get(rd, [])
                if i < len(w): n += 1; e = w[i]["text"] == x["text"]; same += e; df[s] += not e
    print("text %-5s == S %d/%d differs %s | acceptance %.3f" % (a, same, n, {k: c for k, c in df.items() if c}, sum(x for x, _ in acc) / max(1, sum(y for _, y in acc))))
L = {"sparse": "sparse gather engaged", "f32": "f32 accumulation engaged", "topk": "five launches engaged", "kv_rows": "over kv_rows engaged", "unsup": "over K/V rows not supported"}
E = collections.defaultdict(lambda: [0, 0])
for g in glob.glob(os.path.join(O, "srv_*_r*.log")):
    a = re.match(r"srv_(.+)_r\d+\.log", os.path.basename(g)).group(1); t = open(g, errors="replace").read()
    for k, line in L.items(): E[(a, k)][0] += line in t; E[(a, k)][1] += 1
for a in arms: print("engaged %-5s " % a + " ".join("%s %d/%d" % (k, *E[(a, k)]) for k in L))
