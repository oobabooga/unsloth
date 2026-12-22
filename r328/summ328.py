#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ328.py OUT [--selftest]: row 328 gates, fixed 2026-12-22 before any run, in this order.
CLEAN   every arm has every cell in every round.
ENGAGE  TRACE has "GGML_CPU_FA_V4 engaged" lines and COUNT folded value rows; no other arm logs the line. Otherwise VOID.
EXACT   token ids (reasoning + content) and top-20 logprobs of P, R, R_aa, V, TRACE and COUNT identical to R round 0 in every cell; KLD over the
        top 20 is then exactly 0. Any difference = FAIL-ACCURACY.
BADHOST A/A |R_aa / R - 1| (median of paired rounds) <= 2% in every cell; |P / R - 1| is reported (cost of the refactor when off).
SPEED   V / R, median of paired rounds. PROMOTE: d8k or d16k >= +3% and >= 2x the band. RIDER: >= +1.5% and >= 2x the band. A cell below
        -max(1%, band) = REGRESS. Else NO_GAIN.
SHARE   from COUNT, per depth: how much of the time worker 0 spends in few-query flash attention runs in groups of 4, of 2, or ungrouped
        (N = 1), how much of the decode wall time that is, and the share of value rows folded in fours. Reported: it prices the item elsewhere."""
import json, math, re, statistics, sys
from collections import defaultdict
from pathlib import Path
ARMS = ["P", "R", "R_aa", "V"]
NM = {0: "d0", 8192: "d8k", 16384: "d16k"}


def share(eng, rows):
    c = [l for e in eng if e["arm"] == "COUNT" for l in e["count"]]
    out = {}
    pred = {NM.get(r["depth"]): r["predicted_ms"] for r in rows if r["arm"] == "COUNT"}
    us = defaultdict(lambda: defaultdict(int)); rw = defaultdict(lambda: defaultdict(int)); perN = defaultdict(lambda: defaultdict(int))
    for l in c:
        m = re.match(r"FA_COUNT depth=(\w+) N=(\d+) R=(\d+) D=\d+ Hkv=\d+ list=\d ops=(\d+) rows=(\d+) us=(\d+)", l)
        if m:
            d, n, r, ops, row, t = m.group(1), *map(int, m.groups()[1:])
            if n < 64:   # decode, verify and short tails; larger batches are the prompt
                us[d]["R%d" % r] += t; rw[d]["R%d" % r] += row; perN[d]["N%d" % n] += ops
        m = re.match(r"FA_COUNT_V4 depth=(\w+) R=(\d) value_rows=(\d+) folded=(\d+)", l)
        if m and int(m.group(3)):
            out.setdefault(m.group(1), {})["folded_in_fours_R" + m.group(2)] = round(int(m.group(4)) / int(m.group(3)), 4)
    for d in us:
        tot = sum(us[d].values()) or 1; e = out.setdefault(d, {})
        e["fa_time_share"] = {k: round(v / tot, 4) for k, v in sorted(us[d].items())}
        e["row_share"] = {k: round(v / (sum(rw[d].values()) or 1), 4) for k, v in sorted(rw[d].items())}
        e["ops_by_N"] = dict(sorted(perN[d].items(), key=lambda x: int(x[0][1:])))
        if pred.get(d):
            e["fa_of_decode_wall"] = round(tot / 1000 / pred[d], 4)
            e["foldable_of_decode_wall"] = round((us[d].get("R2", 0) + us[d].get("R4", 0)) / 1000 / pred[d], 4)
    return out


def kld(o, r):
    t = 0.0
    for a, b in zip(o, r):
        q = {x[0]: x[1] for x in b}
        t = max(t, sum(math.exp(p) * (p - q[i]) for i, p in a if i in q and p is not None and q[i] is not None))
    return t


def summarize(rows, eng):
    v = {"gates": {}, "speed": {}}
    by = defaultdict(dict)
    for r in rows:
        by[(r["arm"], r["depth"])][r["round"]] = r
    D = sorted({r["depth"] for r in rows}); rounds = sorted({r["round"] for r in rows if r["arm"] in ARMS})
    miss = [(x, d) for x in ARMS for d in D if sorted(by[(x, d)]) != rounds] + [(x, d) for x in ("TRACE", "COUNT") for d in D if not by[(x, d)]]
    v["gates"]["CLEAN"] = "PASS" if rounds and not miss else "FAIL missing %s" % miss
    v["share"] = share(eng, rows)
    tl = sum(e["v4_lines"] for e in eng if e["arm"] == "TRACE"); stray = [e["arm"] for e in eng if e["arm"] in ARMS and e["v4_lines"]]
    fold = any(k.startswith("folded") and x > 0 for s in v["share"].values() for k, x in s.items())
    v["gates"]["ENGAGE"] = "PASS (%d lines)" % tl if tl and fold and not stray else "VOID (trace lines %d, folded %s, stray %s)" % (tl, fold, stray)
    v["trace_kinds"] = sorted({u for e in eng if e["arm"] == "TRACE" for u in e["uniq"]})[:20]
    bad, worst = [], 0.0
    for (x, d), rs in by.items():
        o = by[("R", d)].get(rounds[0]) if rounds else None
        for k, r in rs.items():
            if o is None or r["ids"] != o["ids"] or json.dumps(r["top"]) != json.dumps(o["top"]) or not r["ids"]:
                bad.append((x, d, k))
            if o: worst = max(worst, kld(o["top"], r["top"]))
    v["gates"]["EXACT"] = "PASS" if not bad else "FAIL %s" % bad[:8]
    v["max_top20_kld"] = worst

    def ratio(x, y, d):
        a, b = by[(x, d)], by[(y, d)]
        z = [a[k]["tg"] / b[k]["tg"] for k in a if k in b]
        return statistics.median(z) if z else None
    band = {}
    for d in D:
        aa, pr, vr = ratio("R_aa", "R", d), ratio("P", "R", d), ratio("V", "R", d)
        if None in (aa, pr, vr): continue
        band[d] = abs(aa - 1)
        v["speed"][NM.get(d, d)] = dict({x: round(statistics.median(r["tg"] for r in by[(x, d)].values()), 3) for x in ARMS},
                                       V_vs_R=round(vr - 1, 4), P_vs_R=round(pr - 1, 4), AA=round(aa - 1, 4))
    v["gates"]["BADHOST"] = "PASS" if band and max(band.values()) <= 0.02 else "FAIL band %s" % band
    g = v["gates"]
    if g["CLEAN"] != "PASS": v["verdict"] = "VOID (incomplete)"
    elif g["EXACT"] != "PASS": v["verdict"] = "FAIL-ACCURACY"
    elif not g["ENGAGE"].startswith("PASS"): v["verdict"] = "VOID (not engaged)"
    elif g["BADHOST"] != "PASS": v["verdict"] = "BADHOST"
    else:
        gain = {d: ratio("V", "R", d) - 1 for d in D}
        deep = [(x, band[d]) for d, x in gain.items() if d >= 8192]
        if any(x < -max(0.01, band[d]) for d, x in gain.items()): v["verdict"] = "REGRESS"
        elif any(x >= max(0.03, 2 * b) for x, b in deep): v["verdict"] = "PROMOTE"
        elif any(x >= max(0.015, 2 * b) for x, b in deep): v["verdict"] = "RIDER"
        else: v["verdict"] = "NO_GAIN"
    return v


def selftest():
    top = [[[i, -0.1], [i + 9, -3.0]] for i in range(5)]

    def mk(gain=1.04, aa=1.003, lines=3, d0=1.0, stray=0):
        rows, eng = [], []
        def add(x, k, s):
            for d in (0, 8192, 16384):
                rows.append({"arm": x, "round": k, "depth": d, "tg": (20 + k) * (d0 if x == "V" and d == 0 else 1.0 if d == 0 else s), "ids": list(range(5)), "top": top, "predicted_ms": 1000.0})
            eng.append({"arm": x, "round": k, "rows_lines": 0, "v4_lines": lines if x == "TRACE" else stray, "uniq": ["x"], "threads": [],
                        "count": ["FA_COUNT depth=d16k N=4 R=4 D=512 Hkv=2 list=1 ops=10 rows=640 us=300000", "FA_COUNT depth=d16k N=1 R=1 D=512 Hkv=2 list=1 ops=10 rows=160 us=100000",
                                  "FA_COUNT depth=d16k N=1120 R=1 D=512 Hkv=2 list=1 ops=1 rows=9 us=900000", "FA_COUNT_V4 depth=d16k R=4 value_rows=1000 folded=900"] if x == "COUNT" else []})
        add("TRACE", 0, 1.0); add("COUNT", 0, 1.0)
        for k in range(5):
            for x, s in (("P", 1.0), ("R", 1.0), ("R_aa", aa), ("V", gain)): add(x, k, s)
        return rows, eng
    v = summarize(*mk()); s = v["share"]["d16k"]
    assert v["verdict"] == "PROMOTE" and s["fa_time_share"] == {"R1": 0.25, "R4": 0.75} and s["foldable_of_decode_wall"] == 0.3 and s["folded_in_fours_R4"] == 0.9, v
    assert summarize(*mk(gain=1.02))["verdict"] == "RIDER" and summarize(*mk(gain=1.01))["verdict"] == "NO_GAIN"
    assert summarize(*mk(d0=0.97))["verdict"] == "REGRESS" and summarize(*mk(aa=1.03))["verdict"] == "BADHOST"
    assert summarize(*mk(lines=0))["verdict"].startswith("VOID") and summarize(*mk(stray=1))["verdict"].startswith("VOID")
    r, e = mk(); r[-1] = dict(r[-1], ids=[1, 1, 2, 3, 4]); assert summarize(r, e)["verdict"] == "FAIL-ACCURACY"
    assert summarize(r[:-3], e)["verdict"].startswith("VOID")
    print("summ328 selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit(0)
    o = Path(sys.argv[1]); L = lambda f: [json.loads(x) for x in open(o / f)]  # noqa: E731
    v = summarize(L("results.jsonl"), L("engagement.jsonl"))
    (o / "verdict328.json").write_text(json.dumps(v, indent=1)); print(json.dumps(v, indent=1))
