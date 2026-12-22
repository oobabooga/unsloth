#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ332.py OUT | --selftest: row 332 gates, fixed 2026-12-22 before any run, in this order.
CLEAN   every arm has every cell in every round.
EXACT   token ids and the top-20 logprobs of every arm and round equal R round 0 in every cell (so the top-20 KLD is exactly 0). Else FAIL-ACCURACY.
ENGAGE  Q holds 5263.5 MiB (+-2) more in CPU_REPACK than R; P and R_aa hold the same as R. Else VOID.
BADHOST A/A |R_aa / R - 1| (median of paired rounds) over 2% in any decode cell.
SPEED   Q / R, median of paired rounds. REGRESS: a decode or prompt cell below -max(1%, its band). PROMOTE: d0 or code >= +3% and >= 2x the band.
        RIDER: >= +1.5% and >= 2x the band. Else NO_GAIN.
Reported: extra load seconds, peak RSS, tokens needed to earn the load time back (over 8192: not for a default), P / R."""
import json, statistics as st, sys
ARMS = ("P", "R", "R_aa", "Q")


def summarize(rows):
    by = {(r["arm"], r["cell"], r["round"]): r for r in rows}; C = list(dict.fromkeys(r["cell"] for r in rows)); N = sorted({r["round"] for r in rows}); v = {"gates": {}, "cells": {}}; g = v["gates"]
    miss = [(a, c, n) for a in ARMS for c in C for n in N if (a, c, n) not in by]; g["CLEAN"] = "PASS" if rows and not miss else "FAIL %s" % miss[:6]
    if miss or not rows: v["verdict"] = "VOID (incomplete)"; return v
    bad = [k for k, r in by.items() if not r["ids"] or not r["n_top"] or r["ids"] != by["R", k[1], N[0]]["ids"] or r["top_sha"] != by["R", k[1], N[0]]["top_sha"]]; g["EXACT"] = "PASS" if not bad else "FAIL %s" % bad[:6]
    d = {a: sorted({round(by[a, C[0], n]["repack_mib"] - by["R", C[0], n]["repack_mib"], 1) for n in N}) for a in ARMS}; g["ENGAGE"] = "PASS" if all(abs(x - 5263.5) <= 2 for x in d["Q"]) and d["P"] == d["R_aa"] == [0.0] else "VOID %s" % d
    rat = lambda a, c, k: st.median(by[a, c, n][k] / by["R", c, n][k] for n in N) - 1  # noqa: E731
    band = {}
    for c in C:
        band[c] = abs(rat("R_aa", c, "tg")); v["cells"][c] = dict(R_tg=round(st.median(by["R", c, n]["tg"] for n in N), 3), Q_vs_R=round(rat("Q", c, "tg"), 4), P_vs_R=round(rat("P", c, "tg"), 4), AA=round(rat("R_aa", c, "tg"), 4),
            pp_Q_vs_R=round(rat("Q", c, "pp"), 4), pp_AA=round(rat("R_aa", c, "pp"), 4), accepted="%s/%s" % (by["R", c, N[0]]["draft_acc"], by["R", c, N[0]]["draft_n"]))
    g["BADHOST"] = "PASS" if max(band.values()) <= 0.02 else "FAIL %s" % band
    x = st.median(by["Q", C[0], n]["load_s"] - by["R", C[0], n]["load_s"] for n in N); v["extra_load_s"] = round(x, 2); v["peak_rss_mib"] = {a: max(by[a, c, n]["hwm_mib"] for c in C for n in N) for a in ARMS}
    c = C[0]; q, r = (st.median(by[a, c, n]["tg"] for n in N) for a in ("Q", "R")); v["break_even_tokens"] = round(x / (1 / r - 1 / q)) if q > r and x > 0 else None
    if g["EXACT"] != "PASS": v["verdict"] = "FAIL-ACCURACY"
    elif g["ENGAGE"] != "PASS": v["verdict"] = "VOID (not engaged)"
    elif g["BADHOST"] != "PASS": v["verdict"] = "BADHOST"
    else:
        low = [c for c in C if v["cells"][c]["Q_vs_R"] < -max(0.01, band[c])] + [c + " prompt" for c in C if by["R", c, N[0]]["prompt_n"] > 1000 and v["cells"][c]["pp_Q_vs_R"] < -max(0.01, abs(v["cells"][c]["pp_AA"]))]
        top = [(v["cells"][c]["Q_vs_R"], band[c]) for c in ("d0", "code") if c in C]
        v["verdict"] = "REGRESS %s" % low if low else "PROMOTE" if any(x >= max(0.03, 2 * b) for x, b in top) else "RIDER" if any(x >= max(0.015, 2 * b) for x, b in top) else "NO_GAIN"
    return v


def selftest():
    def mk(q=1.04, aa=1.002, shift=5263.5, pq=1.0, ids=(1, 2)):
        return [dict(arm=a, cell=c, round=n, ids=list(ids) if a == "Q" else [1, 2], top_sha="x", n_top=2, tg=(20 + n) * {"Q": q, "R_aa": aa}.get(a, 1), pp=200 * (pq if a == "Q" else 1), prompt_n=17000 if c == "d16k" else 30,
                     load_s=10 + 3.4 * (a == "Q"), repack_mib=9000 + shift * (a == "Q"), hwm_mib=1, draft_n=3, draft_acc=1) for n in range(5) for a in ARMS for c in ("d0", "code", "d16k")]
    f = lambda **k: summarize(mk(**k))["verdict"]  # noqa: E731
    assert f() == "PROMOTE" and f(q=1.02) == "RIDER" and f(q=1.01) == "NO_GAIN" and f(q=.98).startswith("REGRESS") and f(pq=.97).startswith("REGRESS") and f(aa=1.03) == "BADHOST"
    assert f(shift=0).startswith("VOID") and f(ids=(1, 3)) == "FAIL-ACCURACY" and summarize(mk()[:-1])["verdict"].startswith("VOID") and 1500 < summarize(mk())["break_even_tokens"] < 2100
    print("summ332 selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(); sys.exit(0)
    v = summarize([json.loads(l) for l in open(sys.argv[1] + "/results.jsonl")]); json.dump(v, open(sys.argv[1] + "/verdict332.json", "w"), indent=1); print(json.dumps(v, indent=1))
