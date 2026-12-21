#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Row 281 summary, adapted from o1 row 268 summ268.py via r13 r108 summ108.py. usage: summ281.py OUTDIR [OUTDIR ...]
# Both binaries carry #792 and #802 (QUERY_TILES=1 in every arm); only the test binary carries 108-fa-pack-k8.
# Gates: G0 unit (byte equal unset/0/trace/1, trace iff predicted); G1 PACK_K8 trace lines at D=256 and D=512 for Q=64/65
# in the TRACE arm, none in P / OFF / OFF_aa; G2 P answers the passkey; G3 cache counts; G4 ids + top-20 logprobs and
# llama-perplexity --kl-divergence-base shas identical across arms.
# Speed (main cell follow4032 L=64, gain = OFF/ON - 1 where OFF = the QUERY_TILES-only arm):
#   band_main = A/A of that cell (median over rounds of per-round |OFF-OFF_aa| / |ON-ON_aa|, max of the two).
#   PROMOTE : gain - 2 x band_main >= 3%  (and no control cell slower than 2 x its band, decode within max(1%, 2 x band))
#   RIDER   : gain > 2 x band_main but under PROMOTE;  NO_GAIN : gain <= 2 x band_main.
#   AA_TARGET_MISSED is flagged when band_main >= 2%.
import json, statistics as st, sys, hashlib
from pathlib import Path
from collections import defaultdict

def med(x):
    x = [v for v in x if v == v]
    return st.median(x) if x else float("nan")

def unit(d):
    f = d / "unit" / "unit.jsonl"
    if not f.exists():
        return "MISSING", []
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    bad = [r for r in rows if not r["equal"] or (r["expect_engaged"] != (r["trace_lines"] > 0))]
    return ("PASS" if rows and not bad else "FAIL"), bad

def degenerate(ids):
    if len(ids) < 8:
        return True
    grams = defaultdict(int)
    for i in range(len(ids) - 3):
        grams[tuple(ids[i:i + 4])] += 1
    return max(grams.values()) >= 4 or len(set(ids)) < 0.3 * len(ids)

def leg(d):
    d = Path(d)
    out = {"dir": str(d)}
    res = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()] if (d / "results.jsonl").exists() else []
    eng = [json.loads(l) for l in (d / "engagement.jsonl").read_text().splitlines() if l.strip()] if (d / "engagement.jsonl").exists() else []
    P = json.loads((d / "prompts.json").read_text()) if (d / "prompts.json").exists() else {}
    name = P.get("leg", "?")
    out["leg"] = name
    out["G0_unit"], ub = unit(d)
    if ub:
        out["G0_bad"] = ub[:5]
    # G1
    tr = [e for e in eng if e["arm"] == "TRACE"]
    u = sorted({x for e in tr for x in e["uniq"]})
    out["trace_uniq"] = u
    want = [("D=256 Q=64 ", "D=256 Q=65 "), ("D=512 Q=64 ", "D=512 Q=65 ")]
    g1 = all(any(w in x for w in ws for x in u) for ws in want)
    leak = [e["arm"] for e in eng if e["arm"] in ("P", "OFF", "OFF_aa") and e["trace_lines"]]
    r4 = sorted({e["route4_lines"] > 0 for e in eng})
    out["route4_engaged_all_arms"] = r4 == [True]
    out["G1_engage"] = "PASS" if g1 and not leak else ("FAIL_LEAK" if leak else "FAIL_NOT_ENGAGED")
    # G2 sanity (gemma)
    if name == "gemma":
        s = [r for r in res if r["task"] == "sanity_greedy" and r["arm"] == "P"]
        gl = [r for r in res if r["task"] == "greedy_long" and r["arm"] == "P"]
        ok = [("731904" in r["text"]) for r in s] + [not degenerate(r["ids"]) for r in gl]
        out["G2_sanity"] = "PASS" if s and gl and all(ok) else ("MISSING" if not (s and gl) else "VOID_STOCK_INCOHERENT")
        out["sanity_text_P"] = (s[0]["text"][:60] + " || " + gl[0]["text"][:300]) if s and gl else ""
    else:
        out["G2_sanity"] = "n/a"
    # G3 cache
    # follow4032 must evaluate exactly L. follow960 on Gemma SWA + MTP restores the server's own checkpoint at 955 and
    # evaluates 69 (65 + 4, Q=65 is an engaged shape too); it only has to be the same in every arm.
    pn = defaultdict(set)
    for r in res:
        pn[(r["task"], r["L"], r["rep"])].add(r["prompt_n"])
    miss = [(r["arm"], r["round"], r["task"], r["L"], r["rep"], r["prompt_n"]) for r in res
            if (r["task"] == "follow4032" and r["prompt_n"] != r["L"]) or len(pn[(r["task"], r["L"], r["rep"])]) > 1]
    out["G3_cache"] = "PASS" if not miss else f"PARTIAL ({len(miss)} cells void)"
    out["G3_miss"] = miss[:8]
    out["follow960_prompt_n"] = sorted({r["prompt_n"] for r in res if r["task"] == "follow960"})
    voidk = {(m[2], m[3], m[4]) for m in miss}
    # G4 exact
    sigs = defaultdict(set)
    for r in res:
        sigs[(r["task"], r["L"], r["rep"])].add(hashlib.sha256(r["sig"].encode()).hexdigest())
    diff = [k for k, v in sigs.items() if len(v) > 1 and k not in voidk]
    ppl = {}
    for f in sorted((d / "ppl").glob("*.sha256")) if (d / "ppl").exists() else []:
        ppl[f.stem] = f.read_text().split()[0]
    out["ppl_sha"] = ppl
    pdiff = len(set(ppl.values())) > 1
    out["G4_exact"] = "FAIL" if diff or pdiff else ("PASS" if sigs and ppl else "INCOMPLETE")
    out["G4_diff_keys"] = diff[:8]
    # G5 speed
    ms = defaultdict(lambda: defaultdict(list))            # (task,L) -> arm -> [per-round medians]
    per = defaultdict(list)
    for r in res:
        if (r["task"], r["L"], r["rep"]) in voidk or r["prompt_ms"] is None:
            continue
        per[(r["task"], r["L"], r["arm"], r["round"])].append(r["prompt_ms"])
    for (t, L, arm, rnd), v in per.items():
        ms[(t, L)][arm].append((rnd, med(v)))
    def m(cell, arm):
        return med([x for _, x in ms[cell].get(arm, [])])
    def aa(cell, a1, a2):
        d1 = dict(ms[cell].get(a1, [])); d2 = dict(ms[cell].get(a2, []))
        return med([abs(d1[k] - d2[k]) / d1[k] for k in d1 if k in d2])
    table, bands = [], []
    for cell in sorted(ms):
        off = med([m(cell, "OFF"), m(cell, "OFF_aa")]); on = med([m(cell, "ON"), m(cell, "ON_aa")]); p = m(cell, "P")
        b = max(aa(cell, "OFF", "OFF_aa"), aa(cell, "ON", "ON_aa"))
        bands.append(b)
        table.append({"task": cell[0], "L": cell[1], "P_ms": p, "OFF_ms": off, "ON_ms": on,
                      "gain_pct": 100 * (off - on) / off, "P_vs_OFF_pct": 100 * (p - off) / off, "aa_band_pct": 100 * b})
    band = max([b for b in bands if b == b] or [float("nan")])
    out["table"] = table
    out["band_pct"] = 100 * band
    dec = defaultdict(list)
    for r in res:
        if r["task"] in ("greedy_long", "cold8192") and r.get("predicted_n", 0) and r["predicted_n"] > 8:
            dec[r["arm"]].append(r["predicted_per_second"])
    out["decode_tps"] = {k: med(v) for k, v in dec.items()}
    T = {(x["task"], x["L"]): x for x in table}
    main = T.get(("follow4032", 64), {})
    g = main.get("gain_pct", float("nan")); bm = main.get("aa_band_pct", float("nan"))
    out["main_gain_pct"] = g; out["main_band_pct"] = bm
    out["main_gain_vs_P_pct"] = 100 * (main["P_ms"] - main["ON_ms"]) / main["P_ms"] if main else float("nan")
    out["main_launches"] = {arm: sorted(v) for arm, v in ms[("follow4032", 64)].items()}
    out["AA_target_met"] = bm == bm and bm < 2.0
    ctrl = [x for x in table if x is not main]
    ctrl_bad = [(x["task"], x["L"], round(x["gain_pct"], 2)) for x in ctrl if x["gain_pct"] < -max(2 * x["aa_band_pct"], 1.0)]
    don = med([out["decode_tps"].get("ON", float("nan")), out["decode_tps"].get("ON_aa", float("nan"))])
    doff = med([out["decode_tps"].get("OFF", float("nan")), out["decode_tps"].get("OFF_aa", float("nan"))])
    dec_ok = not (doff == doff and don == don) or (doff - don) / doff <= max(2 * band, 0.01)
    out["decode_on_vs_off_pct"] = 100 * (don - doff) / doff if doff == doff and don == don else float("nan")
    out["ctrl_regress"] = ctrl_bad; out["decode_ok"] = dec_ok
    parent_moved = main and abs(main["P_vs_OFF_pct"]) > max(2 * bm, 1.0)
    out["parent_moved"] = bool(parent_moved)
    bar = 3.0 + 2 * bm
    verdict = "INCOMPLETE"
    if g == g and bm == bm:
        if g >= bar and not ctrl_bad and dec_ok:
            verdict = "PROMOTE"
        elif g > 2 * bm:
            verdict = "RIDER"
        else:
            verdict = "NO_GAIN"
    out["lenient_promote_g_ge_3_and_gt_2band"] = bool(g == g and g >= 3.0 and g > 2 * bm)
    if out["G4_exact"] == "FAIL" or out["G0_unit"] == "FAIL":
        verdict = "FAIL_EXACT"
    elif out["G1_engage"] != "PASS":
        verdict = "VOID_" + out["G1_engage"]
    elif out["G2_sanity"].startswith("VOID"):
        verdict = "VOID_STOCK_INCOHERENT (exactness still read: " + out["G4_exact"] + ")"
    elif parent_moved:
        verdict = "VOID_PARENT_MOVED (" + verdict + ")"
    out["speed_bar_pct"] = bar
    if verdict in ("PROMOTE", "RIDER") and (any(out[k] != "PASS" for k in ["G0_unit", "G3_cache", "G4_exact"]) or
                                          set(ppl) != {"P", "OFF", "ON", "TRACE"} or
                                          not all(out["decode_tps"].get(a, 0) > 0 for a in ["P", "OFF", "ON", "OFF_aa", "ON_aa"])):
        verdict = "INCOMPLETE (" + verdict + ")"
    if verdict in ("PROMOTE", "RIDER", "NO_GAIN") and not out["AA_target_met"]:
        verdict += " AA_TARGET_MISSED"
    out["VERDICT"] = verdict
    return out

if __name__ == "__main__":
    allv = []
    for d in sys.argv[1:]:
        o = leg(d)
        allv.append(o["VERDICT"])
        print(f"== leg {o['leg']} ({o['dir']})")
        for k in ("G0_unit", "G1_engage", "route4_engaged_all_arms", "G2_sanity", "G3_cache", "G4_exact", "band_pct", "main_band_pct", "AA_target_met", "main_gain_pct", "main_gain_vs_P_pct", "speed_bar_pct", "lenient_promote_g_ge_3_and_gt_2band", "parent_moved", "ctrl_regress", "decode_tps", "decode_on_vs_off_pct", "main_launches"):
            print(f"  {k}: {o.get(k)}")
        if o.get("G3_miss"): print(f"  cache misses: {o['G3_miss']}")
        if o.get("G4_diff_keys"): print(f"  DIFF keys: {o['G4_diff_keys']}")
        if o.get("sanity_text_P"): print(f"  P sanity text: {o['sanity_text_P']!r}")
        print(f"  trace: {o['trace_uniq'][:12]}")
        print(f"  ppl sha: {o['ppl_sha']}")
        print("  | task | L | P ms | OFF ms | ON ms | gain % | P vs OFF % | A/A % |")
        for x in o["table"]:
            print(f"  | {x['task']} | {x['L']} | {x['P_ms']:.1f} | {x['OFF_ms']:.1f} | {x['ON_ms']:.1f} | {x['gain_pct']:+.2f} | {x['P_vs_OFF_pct']:+.2f} | {x['aa_band_pct']:.2f} |")
        print(f"  VERDICT {o['VERDICT']}")
        json.dump(o, open(Path(d) / "summary.json", "w"), indent=1, default=str)
    print("ROW281", allv[0] if len(set(allv)) == 1 else "MIXED", "| legs:", allv)
