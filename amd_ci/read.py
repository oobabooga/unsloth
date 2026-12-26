"""read.py [--check] [--arms A,B] DIR... : reads recs_*/*.json.gz. --check: only the set-up, no word on who is right. Without: tables of outputs/slim/V.md."""
import glob, gzip, json, math, random, statistics as st, sys
from collections import defaultdict
av = sys.argv[1:]; CHECK = "--check" in av; AB = (av[av.index("--arms") + 1] if "--arms" in av else "studio,mimir_fix").split(","); dirs = [x for i, x in enumerate(av) if not x.startswith("--") and (i == 0 or av[i - 1] != "--arms")]
T = lambda r, k: (r.get("timings") or {}).get(k) or 0
def load(f):
    d = json.load(gzip.open(f)); w = d["row"]; B = d["blobs"]; w["file"] = f; L = {h: len(json.dumps(x, ensure_ascii=False)) for h, x in B.items()}; seen = set(); again = 0; prev = None; w["drop_at"] = []; last = 0
    main = [r for r in d["reqs"] if B[r["tools"]] and r.get("http") in (None, 200)]
    for r in d["reqs"]:
        parts = r["msgs"] + [r["tools"]]; tot = sum(L[h] for h in parts) or 1; full = T(r, "prompt_n") + T(r, "cache_n"); old = full * sum(L[h] for h in parts if h in seen) / tot; again += max(0, min(T(r, "prompt_n"), old - T(r, "cache_n"))); seen |= set(parts)
    for r in main:
        h = [x for x in r["msgs"] if B[x]["role"] != "system"]; full = T(r, "prompt_n") + T(r, "cache_n")
        if prev is not None and sum(x not in h for x in prev) >= 2 and full < last: w["drop_at"].append(round(last_full * (1 + sum(L[x] for x in h if x not in prev and B[x]["role"] != "user") / tot_last)))  # what the prompt would have been
        prev, last, last_full, tot_last = h, full + T(r, "predicted_n"), full, sum(L[x] for x in r["msgs"] + [r["tools"]])
    w["again_read"] = round(again)
    if w["arm"].startswith("studio"):  # one event comes with every request after a compaction; only a started checkpoint is a new one
        at = [e[1] for e in d["events"] if e[0] == "context_truncated" and e[2].get("checkpoint_started")]; w["comp"] = len(at); done = 0
        for t in w["turns"]: t["comp"] = sum(x < done for x in at); done += t.get("reqs", 0)
    w["compacted"] = bool(w["comp"] or w["drop_at"]); w["d"] = d; return w
rows = [load(f) for d in dirs for f in sorted(glob.glob(d + "/**/recs_*/*.json.gz", recursive=True))]
if CHECK:
    KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty", "chat_template_kwargs"); samp = defaultdict(lambda: defaultdict(int)); err = defaultdict(int); tools = defaultdict(set)
    for w in rows:
        d = w["d"]
        for r in d["reqs"]:
            m = bool(d["blobs"][r["tools"]]); samp["main" if m else "side"][(w["arm"], w["ctx"], json.dumps({k: r["params"].get(k) for k in KEYS}))] += 1
            if m: tools[w["arm"]].add(" ".join(t["function"]["name"] for t in d["blobs"][r["tools"]]))
            if r.get("http") not in (None, 200) or r["error"]: err[w["arm"], w["ctx"], r.get("http"), str(r["error"])[:160]] += 1
    for k in samp: print(k); [print("  ", *a, n) for a, n in sorted(samp[k].items())]
    print("TOOLS", {k: sorted(v) for k, v in tools.items()}); print("ERRORS"); [print("  ", *a, n) for a, n in sorted(err.items(), key=str)]
    for w in rows:
        t = w["turns"]; print(w["ctx"], w["task"], w["seed"], w["arm"], f"req {w['requests']}+{w['side']} calls {w['calls']} comp {w['comp']} drops {len(w['drop_at'])} at {w['drop_at'][:4]} first {w['first']} top {w['top']} refused {w['refused']} allowed {w['allowed']} why '{w['why']}' s {w['secs']:.0f}", ("turns without a request " + str(sum(x.get("why") == "no request" for x in t)) + " skipped " + str(sum(bool(x.get("skipped")) for x in t)) + " comp by turn " + str([x["comp"] for x in t])) if t else "", str(w["err"])[:200])
    sys.exit()
a, b = AB; P = defaultdict(dict)
for w in rows:
    if w["task"] != "probe": P[(w["model"], w["think"], w["ctx"], w["task"], w["seed"])][w["arm"]] = w
def share(x, y):
    """Right share of both in this pair on what depends on compaction, and which of them compacted; None = no compaction in either."""
    who = ("both" if x["compacted"] and y["compacted"] else "only " + (a if x["compacted"] else b)) if x["compacted"] or y["compacted"] else "none"
    if x["task"] != "long" or who == "none": return who, x["right"] / x["n"], y["right"] / y["n"]
    q = [(s, t) for s, t in zip(x["turns"], y["turns"]) if s["kind"] in ("ask", "final") and (s["comp"] or t["comp"])]
    if not q: return "none", x["right"] / x["n"], y["right"] / y["n"]
    n = sum(s["n"] for s, _ in q); return who, sum(s["right"] for s, _ in q) / n, sum(t["right"] for _, t in q) / n
def judge(pairs):
    d = [p[1] - p[0] for p in pairs]; n = len(d)
    if n < 2: return "-"
    win, lose = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d); k = win + lose; p = min(1, 2 * sum(math.comb(k, i) for i in range(min(win, lose) + 1)) / 2 ** k); R = random.Random(1); m = 100 * st.mean(d); bs = sorted(100 * st.mean(R.choices(d, k=n)) for _ in range(4000)); lo, hi = bs[100], bs[3899]; sd = 100 * st.stdev(d); need = math.ceil(7.84 * (sd / 10) ** 2)
    v = f"{b if m > 0 else a} clearly better" if p < .05 and abs(m) >= 5 else "level" if lo > -10 and hi < 10 else "not decided"; return f"{100 * st.mean(p_[0] for p_ in pairs):.0f} / {100 * st.mean(p_[1] for p_ in pairs):.0f} | {m:+.0f} [{lo:+.0f}, {hi:+.0f}] | {win} / {lose}, p {p:.2g} | {n} of {need} | {v}"
def times(ps):
    q = sorted(y["secs"] / max(1, x["secs"]) for x, y in ps); return f"{sum(x['secs'] for x, _ in ps):,.0f} / {sum(y['secs'] for _, y in ps):,.0f} | {st.median(q):.2f}" if q else "- | -"
print(f"## {a} / {b}\n| model | window | set | right % | difference [95%] | {b} won / lost | pairs, needed | verdict | seconds | median ratio |\n|" + "---|" * 10)
groups = defaultdict(list)
for k, g in sorted(P.items(), key=str):
    if a in g and b in g: x, y = g[a], g[b]; who, s, t = share(x, y); groups[k[:3]].append((who, s, t, x, y))
for k, g in groups.items():
    for name, sel in (("DECIDING: at least one compacted", lambda w: w != "none"), ("both", lambda w: w == "both"), ("only " + a, lambda w: w == "only " + a), ("only " + b, lambda w: w == "only " + b), ("none", lambda w: w == "none")):
        z = [x for x in g if sel(x[0])]
        if z: print(f"| {k[0][:18]} {'thinking' if k[1] else 'no thinking'} | {k[2]} | {name} | {judge([(x[1], x[2]) for x in z])} | {times([(x[3], x[4]) for x in z])} |")
print("\n| model | window | task | program | runs | right | s | requests + side | read | read again | from cache % | written | side: read / written / s | compactions | prompt at first | refused | ended by |\n|" + "---|" * 17)
by = defaultdict(list)
for k, g in P.items():
    for arm, w in g.items(): by[k[:4] + (arm,)].append(w); by[k[:3] + ("ALL", arm)].append(w)
for k, g in sorted(by.items(), key=str):
    S = lambda f: sum(w[f] for w in g); at = [w["drop_at"][0] for w in g if w["drop_at"]]; why = defaultdict(int); [why.__setitem__(w["why"], why[w["why"]] + 1) for w in g if w["why"]]
    print(f"| {k[0][:14]} {int(k[1])} | {k[2]} | {k[3]} | {k[4]} | {len(g)} | {S('right')} of {S('n')} | {S('secs'):,.0f} | {S('requests')} + {S('side')} | {S('read'):,} | {S('again_read'):,} | {100 * S('cached') / max(1, S('cached') + S('read')):.0f} | {S('wrote'):,} | {S('side_read'):,} / {S('side_wrote'):,} / {S('side_s'):.0f} | {S('comp')} | {round(st.median(at)) if at else '-'} | {S('refused')} | {dict(why) or '-'} |")
print("\nLong chat: facts right by the number of compactions before the question")
F = defaultdict(lambda: [0, 0]); reads = defaultdict(lambda: [0, 0, 0, 0])
for w in rows:
    for t in w["turns"]:
        if t["kind"] in ("ask", "final"): c = F[w["model"][:14], w["ctx"], w["arm"], min(t["comp"], 4)]; c[0] += t["right"]; c[1] += t["n"]
        r = reads[w["model"][:14], w["ctx"], w["arm"]]; t["kind"] in ("read", "ticket") and (r.__setitem__(0, r[0] + t["right"]), r.__setitem__(1, r[1] + t["n"])); r[2] += bool(t.get("rule")); r[3] += 1
for k in sorted({x[:3] for x in F}, key=str): print(k, {("4+" if c == 4 else c): f"{F[k + (c,)][0]} of {F[k + (c,)][1]}" for c in range(5) if k + (c,) in F}, f"values just read {reads[k][0]} of {reads[k][1]}, rule for the last line kept {reads[k][2]} of {reads[k][3]} answers")
