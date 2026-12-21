#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# o1 r204 summarizer. Gates in this order (accuracy before speed): CLEAN, ENGAGE, EXACT (P == OFF == R: token ids of
# reasoning + content and top-20 logprobs), SPLIT_ACC (RS vs OFF top-1 agreement / logprob drift), BADHOST (A/A), SPEED.
# usage: summ204.py OUT [--selftest]
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

def load(out):
    rows = [json.loads(l) for l in open(Path(out) / "results.jsonl")]
    eng = [json.loads(l) for l in open(Path(out) / "engagement.jsonl")]
    return rows, eng

def summarize(rows, eng):
    v = {"gates": {}, "speed": {}}
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["depth"])].append(r)
    depths = sorted({r["depth"] for r in rows})
    arms = ["P", "OFF", "OFF_aa", "R", "R_aa", "RS"]
    rounds = sorted({r["round"] for r in rows if r["arm"] != "TRACE"})
    missing = [(x, d) for x in arms for d in depths if len(by[(x, d)]) < len(rounds)]
    v["gates"]["CLEAN"] = "PASS" if not missing else f"FAIL missing {missing}"
    tr = [e for e in eng if e["arm"] == "TRACE"]
    rl = sum(e["rows_lines"] for e in tr); sl = sum(e["split_lines"] for e in tr)
    v["gates"]["ENGAGE"] = {"rows_lines": rl, "split_lines": sl, "verdict": "PASS" if rl > 0 or sl > 0 else "VOID (no engagement)",
                            "uniq": sorted({u for e in tr for u in e["uniq"]})[:12]}
    ref = {d: {r["ids_sha"] for r in by[("OFF", d)]} for d in depths}
    bad = []
    for x in ("P", "OFF_aa", "R", "R_aa"):
        for d in depths:
            for r in by[(x, d)]:
                o = by[("OFF", d)][0]
                if r["ids_sha"] != o["ids_sha"] or json.dumps(r["top"]) != json.dumps(o["top"]):
                    bad.append((x, d, r["round"]))
    v["gates"]["EXACT"] = "PASS" if not bad and all(len(s) == 1 for s in ref.values()) else f"FAIL {bad[:8]} off_sets={ {d: len(s) for d, s in ref.items()} }"
    acc = {}
    for d in depths:
        o = by[("OFF", d)][0] if by[("OFF", d)] else None
        for r in by[("RS", d)]:
            if not o:
                continue
            n = 0; same = 0; drift = 0.0; first_div = None
            for i, (a, b) in enumerate(zip(o["top"], r["top"])):
                if not a or not b:
                    break
                n += 1
                same += a[0][0] == b[0][0]
                drift = max(drift, abs(a[0][1] - b[0][1])) if a[0][0] == b[0][0] else drift
                if o["ids"][i] != r["ids"][i]:
                    first_div = i
                    break
            acc.setdefault(d, []).append({"positions": n, "same_top1": same / max(n, 1), "max_top1_dlogprob": drift,
                                          "first_divergence": first_div})
    ok = all(x["same_top1"] >= 0.995 and x["max_top1_dlogprob"] <= 0.02 for l in acc.values() for x in l)
    v["gates"]["SPLIT_ACC"] = {"verdict": "PASS" if ok else "FAIL", "cells": acc}
    med = {(x, d): statistics.median([r["tg"] for r in by[(x, d)]]) for x in arms for d in depths if by[(x, d)]}
    band = {d: max(abs(med[("OFF_aa", d)] / med[("OFF", d)] - 1), abs(med[("R_aa", d)] / med[("R", d)] - 1))
            for d in depths if ("OFF_aa", d) in med and ("R_aa", d) in med}
    v["gates"]["BADHOST"] = "PASS" if band and max(band.values()) <= 0.02 else f"FAIL band {band}"
    for d in depths:
        if ("OFF", d) not in med:
            continue
        v["speed"][d] = {x: round(med[(x, d)], 3) for x in arms if (x, d) in med}
        v["speed"][d]["R_vs_OFF"] = round(med[("R", d)] / med[("OFF", d)] - 1, 4) if ("R", d) in med else None
        v["speed"][d]["RS_vs_R"] = round(med[("RS", d)] / med[("R", d)] - 1, 4) if ("RS", d) in med else None
        v["speed"][d]["band"] = round(band.get(d, 0), 4)
    def verdict(key, acc_ok):
        if not acc_ok:
            return "FAIL-ACCURACY"
        deep = [v["speed"][d][key] for d in depths if d >= 8192 and v["speed"].get(d, {}).get(key) is not None]
        d0 = [v["speed"][d][key] for d in depths if d < 8192 and v["speed"].get(d, {}).get(key) is not None]
        bmax = max(band.values()) if band else 1
        if d0 and min(d0) < -max(bmax, 0.01):
            return "REGRESS-d0"
        if deep and max(deep) >= max(0.03, 2 * bmax):
            return "PROMOTE"
        return "NO_GAIN"
    gates_ok = v["gates"]["CLEAN"] == "PASS" and v["gates"]["ENGAGE"]["verdict"] == "PASS"
    v["verdict_R"] = verdict("R_vs_OFF", v["gates"]["EXACT"] == "PASS") if gates_ok else "VOID"
    v["verdict_RS"] = verdict("RS_vs_R", v["gates"]["SPLIT_ACC"]["verdict"] == "PASS") if gates_ok else "VOID"
    if v["gates"]["BADHOST"] != "PASS" and gates_ok:
        v["verdict_R"] += " (BADHOST)"; v["verdict_RS"] += " (BADHOST)"
    return v

def selftest():
    import random
    rows, eng = [], [{"arm": "TRACE", "round": 0, "rows_lines": 3, "split_lines": 2, "uniq": ["x"], "threads": []}]
    top = [[[i, -0.1]] for i in range(5)]
    for rnd in range(3):
        for x, s in (("P", 1.0), ("OFF", 1.0), ("OFF_aa", 1.0), ("R", 1.1), ("R_aa", 1.1), ("RS", 1.2)):
            for d in (0, 8192, 16384):
                tg = (10 if d == 0 else s * 8) * (1 + random.uniform(-0.002, 0.002))
                rows.append({"arm": x, "round": rnd, "depth": d, "tg": tg, "ids_sha": "a", "ids": list(range(5)), "top": top})
    v = summarize(rows, eng)
    assert v["verdict_R"] == "PROMOTE" and v["verdict_RS"] == "PROMOTE", v
    rows[5]["ids_sha"] = "b"
    assert summarize(rows, eng)["verdict_R"].startswith("FAIL-ACCURACY")
    eng[0]["rows_lines"] = eng[0]["split_lines"] = 0
    assert summarize(rows, eng)["verdict_R"] == "VOID"
    print("selftest 3/3 PASS")

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit(0)
    v = summarize(*load(sys.argv[1]))
    (Path(sys.argv[1]) / "verdict204.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))
