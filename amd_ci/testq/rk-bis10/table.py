# table.py OUTDIR... : cells of both arms side by side; FAULT = the new arm stops where the old one runs, or more than 5% slower / larger, another first loss, a loss that does not fall
import glob, json, statistics, sys
R = {}
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.log")):
        for l in open(f, errors = "replace"):
            if l.startswith("CELL {"):
                x = json.loads(l[5:]); c, a = x["tag"].rsplit(".", 1); R.setdefault(c, {}).setdefault(a, []).append(x)
med = lambda v: statistics.median(v) if v else None
ok = lambda v: bool(v) and all(x.get("ok") for x in v)
def state(v):
    if ok(v): return "runs"
    if not v: return "missing"
    x = next(x for x in v if not x.get("ok")); return f"STOPS {x.get('phase')}: {x.get('error', '')[:110]} @{x.get('at', '')}"
faults = []
print("| cell | old | new | first loss | last loss | first step s | settled ms | peak MiB | reload diff | verdict |\n|---|---|---|---|---|---|---|---|---|---|")
for c, r in R.items():
    o, n = r.get("old", []), r.get("new", []); say = []; kind = c.rsplit(".", 1)[1].split("-")[0]
    def both(k, i = None): return tuple(med([x[k] if i is None else x[k][i] for x in v if x.get("ok") and x.get(k) not in (None, [])]) for v in (o, n))
    if ok(o) and n and not ok(n): say.append("FAULT stops")
    elif n and not ok(n) and o and not ok(o): say.append("both stop")
    elif ok(n) and o and not ok(o): say.append("repaired")
    elif not ok(n): say.append("no result")
    f0, f1, first, ms, pk, ag = both("loss", 0), both("loss", -1), both("step_s", 0), both("settled_ms"), both("peak_later"), both("again")
    if ok(o) and ok(n):
        if ms[1] > ms[0] * 1.05: say.append(f"SLOWER {ms[1] / ms[0] - 1:+.0%}")
        if pk[0] and pk[1] > pk[0] * 1.05: say.append(f"LARGER {pk[1] / pk[0] - 1:+.0%}")
        if first[1] > first[0] * 1.2 + 1: say.append(f"first step {first[1] - first[0]:+.1f} s")
        if kind != "grpo" and abs(f0[1] - f0[0]) > 0.02 * max(abs(f0[0]), 0.1): say.append("OTHER LOSS")
    if ok(n):
        old_finite = ok(o) and all(x["finite"] for x in o)
        if not all(x["finite"] for x in n): say.append("FAULT not finite" if old_finite else "not finite")
        elif kind == "sft" and not f1[1] < f0[1]: say.append("loss does not fall")
        far = lambda v: v is not None and v > 0.05 * max(1, n[0].get("size", 1))
        if far(ag[1]): say.append("RELOAD DIFFERS" + (" in both" if far(ag[0]) else ""))
    t = lambda q, d = 1: " / ".join("-" if v is None else f"{v:.{d}f}" for v in q)
    print(f"| {c} | {state(o)} | {state(n)} | {t(f0, 3)} | {t(f1, 3)} | {t(first)} | {t(ms)} | {t(pk, 0)} | {t(ag, 3)} | {'; '.join(say) or 'ok'} |")
    if any(w[:4] in ("FAUL", "SLOW", "LARG", "OTHE") or w == "RELOAD DIFFERS" for w in say): faults.append(c)
print("REPEAT", " ".join(faults) or "none", "| cells", len(R))
