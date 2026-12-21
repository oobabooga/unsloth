#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ247vk.py OUT: rows.jsonl + r247_status.json -> SUMMARY247.md, verdict247.json (row 247 KV lend, AMD CI Vulkan).
Gate per 12 GB group (correctness first): LEND greedy text identical to A in every compared prompt (d0, chat turns, d32k) and
A_aa identical to A (else the text gate is VOID: the host is not deterministic); no OOM / crash / failed request; the engagement
line 'KV lend: on' in every LEND launch and a 'KV lend: growth' line in every LEND launch. Speed ratios are reported, not gated."""
import json, os, statistics, sys

SC = ["d0", "chat", "d32k"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f(x, p="%.2f"):
    return p % x if isinstance(x, (int, float)) else "-"


def main(out):
    rows = [json.loads(ln) for ln in open(os.path.join(out, "rows.jsonl"), encoding="utf-8") if ln.strip()] \
        if os.path.exists(os.path.join(out, "rows.jsonl")) else []
    st = json.load(open(os.path.join(out, "r247_status.json"), encoding="utf-8"))
    ok = [r for r in rows if r.get("status") == "ok"]
    srv = [r for r in rows if r.get("status") == "srv"]
    bad = [r for r in rows if r.get("status") in ("no_server", "req_error")]
    L = ["# row 247 KV lend on AMD CI gfx1151 Vulkan (%s)" % st.get("os"), "",
         "- source: %s; build %s s; devices %s" % (st.get("src"), st.get("build_s"), st.get("devices")),
         "- Studio commit: %s; capture torch: %s" % (st.get("studio_commit"), st.get("capture_torch")),
         "- void: %s; warn: %s; not run: %s" % (st.get("void"), st.get("warn"), st.get("not_run")), ""]
    verdict = {"os": st.get("os"), "void": st.get("void"), "groups": {}}
    if st.get("void"):
        verdict["verdict"] = "VOID"

    def val(g, a, r, s, key="dec"):
        xs = [x.get(key) for x in ok if x["group"] == g and x["arm"] == a and x["round"] == r and x["scen"] == s]
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        return sum(xs) / len(xs) if s == "chat" else xs[0]

    for gn, gi in (st.get("groups") or {}).items():
        c = gi.get("studio_capture") or {}
        L += ["## %s" % gn, "", "- Studio natural Vulkan argv (%s): `%s` env %s" % (c.get("source"), " ".join(c.get("tail") or []), c.get("env_added")),
              "- 12 GB plan: Vulkan0 free %s MiB, budget %s MiB, --fit-target %s; notes %s" % (gi.get("free_mib"), gi.get("budget_mib"), gi.get("fit_target"), gi.get("notes")),
              "- argv12: `%s`; env %s" % (" ".join(gi.get("argv12") or []), gi.get("env12")), ""]
        arms = ["A", "LEND", "A_aa"]
        rounds = sorted(set(r["round"] for r in ok if r["group"] == gn and r["arm"] in arms))
        L += ["| arm | d0 dec | chat dec | d32k dec | d32k TTFT s | MoE cache MiB (first..last) | KV MiB | grows (from->to, ms) | oom | launches |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        tab = {}
        for a in arms:
            tab[a] = {s: med([val(gn, a, r, s) for r in rounds]) for s in SC}
            ttft = med([val(gn, a, r, "d32k", "ttft") for r in rounds])
            ss = [x for x in srv if x["group"] == gn and x["arm"] == a]
            caches = [(x.get("moe_cache_mib") or [None])[0] for x in ss] + [(x.get("moe_cache_mib") or [None])[-1] for x in ss][-1:]
            grows = [[(int(y["from"]), int(y["to"]), y["ms"]) for y in x.get("grows", [])] for x in ss]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %d | %d |" % (a, f(tab[a]["d0"]), f(tab[a]["chat"]), f(tab[a]["d32k"]), f(ttft),
                     caches, sorted(set(tuple(x.get("kv_mib") or []) for x in ss)), grows, sum(x.get("oom") or 0 for x in ss), len(ss)))
        rat = {a: {s: (tab[a][s] / tab["A"][s]) if tab[a][s] and tab["A"][s] else None for s in SC} for a in ("LEND", "A_aa")}
        L += ["", "| ratio | d0 | chat | d32k |", "|---|---|---|---|"]
        for a in ("LEND", "A_aa"):
            L.append("| %s/A | %s |" % (a, " | ".join(f(rat[a][s], "%.3f") for s in SC)))
        L += ["", "Per round d0 / chat dec:"]
        for r in rounds:
            L.append("- r%d: %s" % (r, " | ".join("%s %s/%s" % (a, f(val(gn, a, r, "d0"), "%.1f"), f(val(gn, a, r, "chat"), "%.1f")) for a in arms)))
        diff, n_cmp = [], {"LEND": 0, "A_aa": 0}
        for r in rounds:
            ref = {(x["scen"], x.get("turn")): x["sha"] for x in ok if x["group"] == gn and x["arm"] == "A" and x["round"] == r}
            for a in ("LEND", "A_aa"):
                got = {(x["scen"], x.get("turn")): x["sha"] for x in ok if x["group"] == gn and x["arm"] == a and x["round"] == r}
                for k, v in ref.items():
                    if k in got:
                        n_cmp[a] += 1
                        if got[k] != v:
                            diff.append((a, r, k[0], k[1]))
                    else:
                        diff.append((a, r, k[0], k[1], "missing"))
        lend_srv = [x for x in srv if x["group"] == gn and x["arm"] == "LEND"]
        engaged = bool(lend_srv) and all(any("KV lend: on" in ln for ln in (x.get("lend_lines") or [])) for x in lend_srv)
        grown = bool(lend_srv) and all(x.get("grows") for x in lend_srv)
        off_lines = sorted(set(ln.split("KV lend off:")[-1].strip() for x in lend_srv for ln in (x.get("lend_lines") or []) if "KV lend off" in ln))
        leak = [x["arm"] for x in srv if x["group"] == gn and x["arm"] in ("A", "A_aa") and any("KV lend: on" in ln for ln in (x.get("lend_lines") or []))]
        oom = sum(x.get("oom") or 0 for x in srv if x["group"] == gn and x["arm"] in arms)
        errs = [e for x in srv if x["group"] == gn for e in (x.get("errors") or []) if "failed to restore" not in e]
        gbad = [b for b in bad if b.get("group") == gn and b.get("arm") in arms]
        lend_diff = [x for x in diff if x[0] == "LEND"]
        aa_diff = [x for x in diff if x[0] == "A_aa"]
        expected = 5 * len(rounds)  # d0 + 3 chat turns + d32k per round
        if st.get("void") or not rounds or n_cmp["LEND"] < expected or not engaged or aa_diff:
            v = "VOID"
        elif lend_diff or oom or errs or gbad or not grown or leak:
            v = "FAIL"
        else:
            v = "PASS"
        why = []
        if not engaged:
            why.append("LEND not engaged (%s)" % (off_lines or "no KV lend line"))
        if aa_diff:
            why.append("A_aa text differs from A: host nondeterministic, text gate void")
        if n_cmp["LEND"] < expected:
            why.append("LEND compared %d < %d" % (n_cmp["LEND"], expected))
        L += ["", "Text identity vs A: LEND %d compared, %d differ %s; A_aa %d compared, %d differ %s" % (
            n_cmp["LEND"], len(lend_diff), lend_diff[:10], n_cmp["A_aa"], len(aa_diff), aa_diff[:10]),
              "Engagement: LEND 'KV lend: on' in %d/%d launches, growth in %d/%d; off reasons %s; leak into A/A_aa %s" % (
            sum(any("KV lend: on" in ln for ln in (x.get("lend_lines") or [])) for x in lend_srv), len(lend_srv),
            sum(bool(x.get("grows")) for x in lend_srv), len(lend_srv), off_lines, leak),
              "LEND r0 KV lend lines:"] + ["    %s" % ln.strip()[:400] for ln in ((lend_srv[0].get("lend_lines") or []) if lend_srv else [])] + [
              "Draft lines (LEND r0): %s" % ((lend_srv[0].get("draft_lines") if lend_srv else None),),
              "Errors: %s; failed rows: %s" % (errs[:5], [json.dumps(b)[:200] for b in gbad][:5]),
              "", "**%s: %s** %s" % (gn, v, "; ".join(why)), ""]
        # natural-size probe
        nat = {a: [x for x in srv if x["group"] == gn and x["arm"] == a] for a in ("A_nat", "LEND_nat")}
        nat_cmp = None
        if nat["A_nat"] or nat["LEND_nat"]:
            ra = {(x["scen"], x.get("turn")): x["sha"] for x in ok if x["group"] == gn and x["arm"] == "A_nat"}
            rl = {(x["scen"], x.get("turn")): x["sha"] for x in ok if x["group"] == gn and x["arm"] == "LEND_nat"}
            nd = [k for k in ra if k in rl and ra[k] != rl[k]]
            nat_cmp = {"compared": len([k for k in ra if k in rl]), "differ": nd,
                       "dec": {a: {s: val(gn, a, 0, s) for s in ("d0", "chat")} for a in ("A_nat", "LEND_nat")},
                       "lend_lines": [ln for x in nat["LEND_nat"] for ln in (x.get("lend_lines") or [])][:4],
                       "moe_cache": [x.get("moe_cache_lines") for x in nat["A_nat"]][:1], "oom": sum(x.get("oom") or 0 for a in nat for x in nat[a])}
            L += ["Natural-size probe (Studio's own Vulkan argv, 1 round, d0 + chat): %s" % json.dumps(nat_cmp)[:1500], ""]
        verdict["groups"][gn] = {"verdict": v, "why": why, "lend_over_a": rat["LEND"], "aa_over_a": rat["A_aa"], "n_compared": n_cmp,
                                 "lend_text_diffs": lend_diff, "aa_text_diffs": aa_diff, "oom": oom, "engaged": engaged, "grown": grown,
                                 "off_reasons": off_lines, "natural": nat_cmp, "medians": tab}
    gv = [x["verdict"] for x in verdict["groups"].values()]
    verdict.setdefault("verdict", "VOID" if not gv or "VOID" in gv and "FAIL" not in gv else ("FAIL" if "FAIL" in gv else "PASS"))
    L.insert(1, "**Verdict: %s** (%s)" % (verdict["verdict"], ", ".join("%s %s" % (k, x["verdict"]) for k, x in verdict["groups"].items())))
    open(os.path.join(out, "SUMMARY247.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(verdict, open(os.path.join(out, "verdict247.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
