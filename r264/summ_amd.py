#!/usr/bin/env python3
"""r264 pin gfx1151 leg summary. usage: summ_amd.py OUTDIR  (prints SUMM lines, writes OUTDIR/summary.json)
- test-backend-ops: OUTDIR/tbo/tbo_<OP>_<arm>.log -> pass/total, failing test ids, on vs off id sets, engagement lines
- perplexity: OUTDIR/ppl/*.log -> final estimate, KLD lines, engagement counts, nan
- qbench: OUTDIR/qb/rows.jsonl -> decode tok/s median [min-max] per arm x scen, delta vs S, per-round pairs,
  greedy text equality vs S per (round, scen), engagement lines per launch, nan in server logs"""
import collections, glob, json, os, re, statistics as st, sys

O = sys.argv[1]
S = {}
ENG = {"sparse": "sparse gather engaged", "f32": "sparse gather with f32 accumulation engaged",
       "five": "multi-block radix select in five launches engaged"}
NAN = re.compile(r"\b(nan|-nan|inf|-inf)\b", re.I)


def eng(t):
    return {k: t.count(v) for k, v in ENG.items()}


# ---- test-backend-ops
tbo = {}
for f in sorted(glob.glob(os.path.join(O, "tbo", "tbo_*.log"))):
    m = re.match(r"tbo_(.+)_(off|on)\.log$", os.path.basename(f))
    if not m:
        continue
    t = re.sub(r"\x1b\[[0-9;]*m", "", open(f, encoding="utf-8", errors="replace").read())
    p = re.findall(r"(\d+)/(\d+) tests passed", t)
    fails = sorted(set(re.sub(r"\s+", " ", x.strip()) for x in re.findall(r"^\s*([A-Z_]+\(.*\)):?\s.*\bFAIL\b", t, re.M)))
    rc = re.findall(r"^RC (\-?\d+)", t, re.M)
    tbo.setdefault(m.group(1), {})[m.group(2)] = {
        "passed": [list(map(int, x)) for x in p], "fail_ids": fails, "n_fail": len(fails),
        "ok_backend": bool(re.search(r"Backend \S+: OK|\bOK\s*$", t, re.M)) and not re.search(r"Backend \S+: FAIL", t),
        "rc": int(rc[-1]) if rc else None, "engaged": eng(t), "not_supported": t.count("not supported")}
S["tbo"] = tbo
for op, d in tbo.items():
    for arm in ("off", "on"):
        if arm in d:
            x = d[arm]
            print("SUMM tbo %-18s %-3s rc %s passed %s fails %d not_supported %d engaged %s" % (
                op, arm, x["rc"], x["passed"], x["n_fail"], x["not_supported"], x["engaged"]))
            for i in x["fail_ids"][:20]:
                print("SUMM tbo   FAIL %s %s %s" % (op, arm, i))
    if "off" in d and "on" in d:
        same = d["off"]["passed"] == d["on"]["passed"] and d["off"]["fail_ids"] == d["on"]["fail_ids"]
        print("SUMM tbo %-18s on vs off: %s" % (op, "MATCH" if same else "DIFFER"))

# ---- perplexity / cmp
ppl = {}
for f in sorted(glob.glob(os.path.join(O, "ppl", "*.log"))):
    t = open(f, encoding="utf-8", errors="replace").read()
    n = os.path.basename(f)[:-4]
    fe = re.findall(r"Final estimate.*", t)
    kl = {k: re.findall(r"^%s\s*:?\s*(.*)$" % re.escape(k), t, re.M) for k in ("Mean    KLD", "Maximum KLD", "99.9%   KLD", "Same top p", "Mean PPL(Q)", "Mean PPL(base)")}
    kl2 = [l.strip() for l in t.splitlines() if re.match(r"^(Mean +KLD|Maximum KLD|99\.9% +KLD|99\.0% +KLD|Same top p|Mean PPL)", l)]
    ppl[n] = {"final": fe[-1] if fe else None, "kld": kl2, "engaged": eng(t), "nan_lines": len([l for l in t.splitlines() if NAN.search(l) and ("estimate" in l or "[" in l[:3] or "KLD" in l or "PPL" in l)]),
              "rc": (re.findall(r"^RC (\-?\d+)", t, re.M) or [None])[-1], "fa_cmp_lines": len(re.findall(r"FA_CMP \d+:", t))}
    print("SUMM ppl %-14s rc %s %s | %s | engaged %s nan %d cmp %d" % (n, ppl[n]["rc"], ppl[n]["final"], " ; ".join(kl2), ppl[n]["engaged"], ppl[n]["nan_lines"], ppl[n]["fa_cmp_lines"]))
S["ppl"] = ppl

# ---- qbench
f = os.path.join(O, "qb", "rows.jsonl")
rows = [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else []
SCEN = ["d0", "d16k", "d64k"]
ok = [r for r in rows if r.get("status") == "ok" and r.get("scen")]
bad = [r for r in rows if r.get("status") not in ("ok", "peak")]
L = collections.defaultdict(lambda: collections.defaultdict(dict))
T = {}
for r in ok:
    L[r["arm"]][r["scen"]][r["round"]] = r.get("dec")
    T[(r["arm"], r["round"], r["scen"])] = r
q = {"rows": len(rows), "not_ok": bad[:20], "table": {}, "greedy": {}, "engaged": {}, "nan": {}}
print("SUMM qbench rows %d not ok %d %s" % (len(rows), len(bad), [(b.get("arm"), b.get("round"), b.get("status"), b.get("scen")) for b in bad][:10]))


def med(a, s):
    v = [x for x in L[a][s].values() if x]
    return st.median(v) if v else None


for a in [x for x in ("S", "ON", "FUSED", "F32", "S_aa") if x in L]:
    parts = []
    for s in SCEN:
        v = [x for x in L[a][s].values() if x]
        if not v:
            parts.append("%s -" % s); continue
        m, ms = med(a, s), med("S", s)
        d = (m / ms - 1) * 100 if ms else None
        q["table"].setdefault(a, {})[s] = {"median": m, "min": min(v), "max": max(v), "n": len(v), "vs_S_pct": d,
                                           "per_round": {str(k): L[a][s][k] for k in sorted(L[a][s])}}
        parts.append("%s %.2f [%.2f-%.2f] n%d %s" % (s, m, min(v), max(v), len(v), "%+.2f%%" % d if d is not None else "-"))
    print("SUMM qb %-5s %s" % (a, " | ".join(parts)))
for a in ("ON", "FUSED", "F32", "S_aa"):
    if a in L:
        print("SUMM qb pairs %-5s %s" % (a, " ".join("%s %s" % (s, [round(100 * (L[a][s][r] / L["S"][s][r] - 1), 2) for r in sorted(L[a][s])
                                                                   if r in L["S"][s] and L[a][s][r] and L["S"][s][r]]) for s in SCEN)))
# greedy equality vs S
for a in ("ON", "FUSED", "F32", "S_aa"):
    same = diff = 0; dl = []
    for (arm, rd, s), r in T.items():
        if arm != a:
            continue
        b = T.get(("S", rd, s))
        if not b:
            continue
        if r["sha"] == b["sha"]:
            same += 1
        else:
            diff += 1
            ta, tb = r.get("text", ""), b.get("text", "")
            k = next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]), min(len(ta), len(tb)))
            dl.append({"round": rd, "scen": s, "first_diff_char": k, "len": [len(tb), len(ta)], "S": tb[max(0, k - 40):k + 60], a: ta[max(0, k - 40):k + 60]})
    q["greedy"][a] = {"same": same, "differ": diff, "diffs": dl}
    print("SUMM greedy %-5s vs S: same %d differ %d %s" % (a, same, diff, [(d["round"], d["scen"], d["first_diff_char"], d["len"]) for d in dl]))
# draft acceptance
for a in L:
    acc = [(r.get("draft_acc") or 0) / r["draft_n"] for (arm, rd, s), r in T.items() if arm == a and r.get("draft_n")]
    if acc:
        print("SUMM draft-acceptance %-5s median %.3f n %d" % (a, st.median(acc), len(acc)))
# engagement + nan per launch
for g in sorted(glob.glob(os.path.join(O, "qb", "srv_*_r*.log"))):
    m = re.match(r"srv_(.+)_r(\d+)\.log", os.path.basename(g))
    t = open(g, encoding="utf-8", errors="replace").read()
    e = eng(t)
    for k, v in e.items():
        q["engaged"].setdefault(m.group(1), {}).setdefault(k, []).append(v)
    q["nan"].setdefault(m.group(1), []).append(len(re.findall(r"\bnan\b", t, re.I)))
for a, d in sorted(q["engaged"].items()):
    print("SUMM engaged %-5s per launch %s | nan-words per launch %s" % (a, {k: v for k, v in d.items()}, q["nan"].get(a)))
empty = [(r["arm"], r["round"], r["scen"]) for r in ok if not r.get("text")]
print("SUMM empty-text rows %s" % empty)
q["empty"] = empty
S["qbench"] = q
json.dump(S, open(os.path.join(O, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
