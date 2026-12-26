"""cmpl.py DIR BASEARM OURARM [detail]: request by request, base against ours"""
import json, glob, sys, os, difflib
d, A, B = sys.argv[1:4]; det = len(sys.argv) > 4; seen = {}
def first(L):  # index of the first request of another kind than main, or the first after a shrink
    for i, r in enumerate(L):
        if r["kind"] != "main": return i
    return len(L)
print("scen window mode | first difference, kinds of difference before the first compaction | compaction starts at tokens (requests before it) | main+other requests | 400 | max_tokens differ | first request s | secs | cpu | rss")
for f in sorted(glob.glob(f"{d}/{A}.*.json"), key=lambda x: (x.split(".")[1], x.split(".")[3], int(x.split(".")[2]))):
    g = f"{d}/{B}" + os.path.basename(f)[len(A):]
    if not os.path.exists(g): print(os.path.basename(f), "missing"); continue
    a, b = json.load(open(f)), json.load(open(g)); x, y = a["log"], b["log"]; i, j = first(x), first(y); k = min(i, j); diffs = []; mx = []
    for n in range(k):
        for u, v in zip(x[n]["msgs"], y[n]["msgs"]):
            if u != v and (u, v) not in diffs: diffs.append((u, v))
        if len(x[n]["msgs"]) != len(y[n]["msgs"]): diffs.append(("count", str((n, len(x[n]["msgs"]), len(y[n]["msgs"])))))
        if x[n]["rest"] != y[n]["rest"]: mx.append((n, x[n]["max"], y[n]["max"]))
    pt = lambda L, i: L[i - 1]["pt"] if i else 0
    s = lambda r, L: f"{sum(q['kind']=='main' for q in L)}+{sum(q['kind']!='main' for q in L)}"
    print(a["scen"], a["window"], a["mode"], "|", len(diffs), "|", pt(x, i), f"({i})", pt(y, j), f"({j})", "|", s(a, x), s(b, y), f"comp {a['compactions']}/{b['compactions']} skip {a['skipped']}/{b['skipped']}", "|", sum("http" in q for q in x), sum("http" in q for q in y), "| max", mx[:3], len(mx), "| s1", x[0]["t"] if x else None, y[0]["t"] if y else None, "gets", len(a["gets"]), len(b["gets"]), "|", a["secs"], b["secs"], "|", a["cpu"], b["cpu"], "|", a["rss_mb"], b["rss_mb"], "| rc", a["rc"], b["rc"], "done", a["done"], b["done"], "of", a["n"])
    if det:
        for u, v in diffs:
            u1, v1 = [t.replace("\\n", "\n").replace('\\"', '"').splitlines() for t in (u, v)]; t = [l[:260] for l in difflib.unified_diff(u1, v1, n=0, lineterm="") if not l.startswith(("---", "+++", "@@"))]; key = "".join(t)[:150]
            if key not in seen: seen[key] = 1; print("     DIFF", *t[:8], sep="\n       ")
