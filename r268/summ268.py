#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Row 268 summary (o1 r193). usage: summ268.py OUTDIR [OUTDIR ...]   (each OUTDIR = one leg: unit/, ppl/, results.jsonl)
# Gates (per leg):
#   G0 unit      : test-cpu-fa-query-tiles off == trace == 1 byte for byte on every case, engaged cases traced, bypass silent.
#   G1 engage    : TRACE server logs >= 1 line at the target Q (gemma: Q=64 D=256 and D=512, nth=threads; qwen: Q=512 D=256);
#                  route4 engaged line present (AVX-512 VNNI hosts) in every arm; OFF / OFF_aa / P arms print no tile line.
#   G2 sanity    : gemma only. P (stock) answers the passkey after the 4032 prefix + 64-token question, and its 128-token
#                  greedy summary (same prefix) is not degenerate (no 4-gram x4, >= 30% distinct tokens). Fails => leg VOID (the stock CPU Gemma bug, not 268).
#   G3 cache     : follow4032 evaluated exactly L tokens; every key evaluated the same count in every arm. Else VOID cell.
#   G4 exact     : per request key, token ids + top-20 logprobs identical across P, OFF, OFF_aa, ON, ON_aa, TRACE and all
#                  rounds; llama-perplexity --kl-divergence-base files byte equal P == OFF == ON == TRACE. Any diff => FAIL.
#   G5 speed     : medians over rounds. band = max over cells of the A/A spread (|OFF-OFF_aa|, |ON-ON_aa| per round, median).
#                  BADHOST if band > 3%. Parent check: |P vs OFF| <= 2 x band (else VOID: patch moved the off path).
#                  GO     : gemma follow4032 L=64 gain >= max(1%, 2 x band) AND follow960 (960+64, evaluates 69) gain > band
#                           AND no control cell (bypass lengths 96/128/256, cold4096) slower than 2 x band
#                           AND decode (greedy_long predicted_per_second) within 2 x band.
#                  qwen   : cold16384 gain >= max(1%, 2 x band) => GO, else WEAK (secondary check only).
#                  WEAK   : exact, engaged, gain > 0 but under the bar.  NOGAIN: gain <= band.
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
    want = ["Q=64 H=16 D=256", "Q=64 H=16 D=512"] if name == "gemma" else ["Q=512 H=16 D=256"]
    g1 = all(any(w in x for x in u) for w in want)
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
    bar = max(1.0, 200 * band)
    verdict = "INCOMPLETE"
    if band == band:
        if band > 0.03:
            verdict = "BADHOST"
        elif any(abs(x["P_vs_OFF_pct"]) > max(200 * band, 1.0) for x in table):
            verdict = "VOID_PARENT_MOVED"
        elif name == "gemma":
            g = T.get(("follow4032", 64), {}).get("gain_pct", float("nan"))
            g960 = T.get(("follow960", 64), {}).get("gain_pct", float("nan"))
            ctrl = [x for x in table if (x["task"] == "follow4032" and x["L"] in (96, 128, 256)) or x["task"] == "cold4096"]
            ctrl_bad = [x for x in ctrl if x["gain_pct"] < -200 * band]
            don = med([out["decode_tps"].get("ON", float("nan")), out["decode_tps"].get("ON_aa", float("nan"))])
            doff = med([out["decode_tps"].get("OFF", float("nan")), out["decode_tps"].get("OFF_aa", float("nan"))])
            dec_ok = not (doff == doff and don == don) or abs(don - doff) / doff <= max(2 * band, 0.01)
            if g >= bar and g960 > 100 * band and not ctrl_bad and dec_ok:
                verdict = "GO"
            elif g > 100 * band:
                verdict = "WEAK"
            else:
                verdict = "NOGAIN"
            out["ctrl_regress"] = ctrl_bad
            out["decode_ok"] = dec_ok
        else:
            g = T.get(("cold16384", 16384), {}).get("gain_pct", float("nan"))
            verdict = "GO" if g >= bar else ("WEAK" if g > 100 * band else "NOGAIN")
    if out["G4_exact"] == "FAIL" or out["G0_unit"] == "FAIL":
        verdict = "FAIL_EXACT"
    elif out["G1_engage"] != "PASS":
        verdict = "VOID_" + out["G1_engage"]
    elif out["G2_sanity"].startswith("VOID"):
        verdict = "VOID_STOCK_INCOHERENT (exactness still read: " + out["G4_exact"] + ")"
    out["speed_bar_pct"] = bar
    out["VERDICT"] = verdict
    return out

if __name__ == "__main__":
    allv = []
    for d in sys.argv[1:]:
        o = leg(d)
        allv.append(o["VERDICT"])
        print(f"== leg {o['leg']} ({o['dir']})")
        for k in ("G0_unit", "G1_engage", "route4_engaged_all_arms", "G2_sanity", "G3_cache", "G4_exact", "band_pct", "speed_bar_pct", "decode_tps"):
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
    print("ROW268", "GO" if "GO" in allv[:1] else (allv[0] if allv else "NONE"), "| legs:", allv)
