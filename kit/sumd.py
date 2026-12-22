#!/usr/bin/env python3
"""sumd.py OUTDIR LEG: arms vs the first base arm (N or M2), A/A twins, acceptance, first token, VRAM, greedy text against R and base."""
import json, os, statistics as S, sys
od = sys.argv[1]; R = [json.loads(l) for l in open(os.path.join(od, "rows.jsonl")) if l.strip()]
eng = [r for r in R if r["status"] == "engage"]; B = "N" if any(r.get("arm") == "N" for r in R) else "M2"
print("bad", [(r.get("arm"), r.get("round"), r["status"], str(r.get("err"))[:120]) for r in R if r["status"] in ("no_server", "req_error")] + [(r["arm"], r["round"], "oom/died") for r in eng if r.get("oom") or r.get("server_died")])
for r in eng: print("launch %-6s r%d load1 %-5s vram_max %s free_min %s reserve %s kv %s impl %s" % (r["arm"], r["round"], r.get("load1"), r.get("max_used_mib"), r.get("min_free_mib"), r.get("reserves_mib"), r.get("kv_mib"), {k: (v["gen_drafts"], v["gen_tokens"], v["acc_tokens"]) for k, v in (r.get("impl_stats") or {}).items()}))
arms = [a for a in dict.fromkeys(r.get("arm") for r in R) if a and not a.endswith("_lp") and not a.endswith("_aa")]
def met(a, k, c, f="dec"):
    x = [r for r in R if r.get("arm") == a and r.get("round") == k and r.get("scen") == c and r["status"] == "ok"]
    if not x: return None
    if c == "edit" and f == "dec": return sum(r["n"] for r in x) / sum(r["wall"] for r in x)
    v = [r[f] for r in x if r.get(f)]; return S.mean(v) if v else None
rounds = sorted({r["round"] for r in eng})
for c in ("d0", "chat", "d16k", "edit", "mix4_fresh", "mix4_copy", "mix4_all"):
    base = {k: S.mean([v for v in (met(B, k, c), met(B + "_aa", k, c)) if v] or [0]) for k in rounds}
    aa = [abs(met(a + "_aa", k, c) / met(a, k, c) - 1) * 100 for a in arms for k in rounds if met(a, k, c) and met(a + "_aa", k, c)]
    print("%-10s A/A max %.1f%% (median %.1f) | %s" % (c, max(aa or [0]), S.median(aa or [0]), " | ".join("%s %.1f tok/s %s%s" % (a, S.median([met(a, k, c) for k in rounds if met(a, k, c)] or [0]),
          "" if a == B else "%+.1f%% " % S.median([(met(a, k, c) / base[k] - 1) * 100 for k in rounds if met(a, k, c) and base[k]] or [0]), "" if a == B else ["%+.1f" % ((met(a, k, c) / base[k] - 1) * 100) for k in rounds if met(a, k, c) and base[k]]) for a in arms)))
for c in ("d0", "d16k", "edit", "mix4_copy"): print("first token s %-9s %s" % (c, {a: round(S.median([met(a, k, c, "ttft") for k in rounds if met(a, k, c, "ttft")] or [0]), 3) for a in arms}))
for c in ("d0", "chat", "d16k", "edit"):
    print("accept %-6s %s" % (c, {a: round(sum(r.get("draft_acc") or 0 for r in R if r.get("arm") == a and r.get("scen") == c) / max(1, sum(r.get("draft_n") or 0 for r in R if r.get("arm") == a and r.get("scen") == c)), 3) for a in arms}))
lp = {}
for r in R:
    if r.get("scen") == "textlp" and r["status"] == "ok": lp.setdefault(r["arm"][:-3], {})[r["tag"]] = r
gap = lambda t: round(t[1][0][1] - t[1][1][1], 4) if len(t[1]) > 1 and None not in (t[1][0][1], t[1][1][1]) else None
n = {"same": 0, "near": 0, "REAL": 0}
for a in lp:
    for ref in ("R", B):
        if a == ref or ref not in lp or (a, ref) == ("R", B): continue
        for tag, x in lp[a].items():
            y = lp[ref].get(tag)
            if not y or (tag.startswith("chat") and any(lp[a][tag[:-1] + str(k)]["sha_c"] != lp[ref][tag[:-1] + str(k)]["sha_c"] for k in range(int(tag[-1])))): continue
            i = next((i for i in range(min(len(x["toks"]), len(y["toks"]))) if x["toks"][i][0] != y["toks"][i][0]), None)
            if i is None: n["same"] += 1; continue
            g = gap(y["toks"][i]); near = g is not None and g <= 0.25 and x["toks"][i][0] in [t[0] for t in y["toks"][i][1]]; n["near" if near else "REAL"] += 1
            print("text %s vs %s %s token %d margin %s -> %s" % (a, ref, tag, i, g, "near tie" if near else "REAL"))
print("text pairs", n)
