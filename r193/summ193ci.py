#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ193ci.py OUT: row 193 (154a GGML_HIP_HC_PROMPT_FUSE) verdict for the AMD CI gfx1151 leg, from out/r193_status.json.
Same rules as the DEGIMA summ193.py. Metric = llama-server timings (prompt_per_second for pp8k / pp32k, predicted_per_second for
d0 / chat, chat = mean of 3 turns). Ratio = median over rounds of HC / S; band = max |S_aa / S - 1| over rounds.
  VOID       HC eng log lacks the GGML_HIP_HC_PROMPT_FUSE=1 fusing line, S printed any fusing line, the op test failed in either arm
             or printed no fusing line under HC, the gate unit test failed, BADHOST, or nothing measured
  FAIL_TEXT  HC text != S on a stable cell (S == S_aa in that round)
  REGRESS    d0 or chat below 1 - max(1%, band)
  NOISY      band(pp8k) >= 1.5% and the gain does not clear 3 x band
  PROMOTE    pp8k >= 1 + max(2.5%, band), pp32k not below 1 - band
  RIDER      pp8k >= 1 + max(1%, band);  NEUTRAL otherwise."""
import json, os, statistics as st, sys

SC = ("pp8k", "pp32k", "d0", "chat")


def main():
    out = sys.argv[1]
    S = json.load(open(os.path.join(out, "r193_status.json"), encoding="utf-8"))
    rows = [r for r in (S.get("rows") or {}).get("q4", []) if not r.get("error")]
    v, h = {}, {}
    for r in rows:
        for s in SC:
            x = (r.get(s) or {}).get("tps")
            if x:
                v[(r["arm"], r["round"], s)] = x
        for s in ("d0", "chat"):
            m = (r.get(s) or {}).get("md5")
            if m:
                h[(r["arm"], r["round"], s)] = m if isinstance(m, list) else [m]
        for k, m in (r.get("ident") or {}).items():
            h[(r["arm"], r["round"], k)] = [m]

    def ratio(s):
        xs = [v[("HC", rd, s)] / v[("S", rd, s)] for rd in range(9) if ("HC", rd, s) in v and ("S", rd, s) in v]
        return st.median(xs) if xs else None

    def band(s):
        xs = [abs(v[("S_aa", rd, s)] / v[("S", rd, s)] - 1) for rd in range(9) if ("S_aa", rd, s) in v and ("S", rd, s) in v]
        return max(xs) if xs else None
    R = {s: ratio(s) for s in SC}
    B = {s: band(s) for s in SC}
    diffs, unstable = [], []
    for (a, rd, k), m in sorted(h.items()):
        if a != "HC" or ("S", rd, k) not in h:
            continue
        ms, ma = h[("S", rd, k)], h.get(("S_aa", rd, k), h[("S", rd, k)])
        if ms != ma:
            unstable.append("r%d %s" % (rd, k))
        elif m != ms:
            diffs.append("r%d %s" % (rd, k))
    eng = (S.get("eng") or {}).get("q4") or {}
    eng_hc = ((eng.get("HC") or {}).get("lines") or {}).get("GGML_HIP_HC_PROMPT_FUSE", 0)
    eng_s = ((eng.get("S") or {}).get("lines") or {}).get("ANY_HC_FUSE", 0)
    eng_md5_same = (eng.get("HC") or {}).get("md5") == (eng.get("S") or {}).get("md5") and (eng.get("HC") or {}).get("ident") == (eng.get("S") or {}).get("ident")
    ops = S.get("ops") or {}
    op_ok = bool(ops) and all(o.get("ok_gate") for o in ops.values())
    op_fuse = {k: (o["S"].get("any_fuse_lines"), o["ON"].get("fuse_lines")) for k, o in ops.items()}
    op_fuse_ok = bool(ops) and all(s_ == 0 and (on or 0) > 0 for s_, on in op_fuse.values())
    gate_ok = (S.get("gate_test") or {}).get("rc") == 0
    why = []
    if S.get("void"):
        why.append("void: %s" % S["void"])
    if S.get("badhost"):
        why.append("BADHOST")
    if not eng_hc:
        why.append("HC fusing line absent in the eng pass")
    if eng_s:
        why.append("S printed a fusing line")
    if not op_ok:
        why.append("op gate failed")
    if not op_fuse_ok:
        why.append("op test fusing lines S/HC %s" % op_fuse)
    if not gate_ok:
        why.append("gate unit test rc %s" % (S.get("gate_test") or {}).get("rc"))
    b = lambda s: B[s] or 0.0  # noqa: E731
    if why or not v:
        verdict = "VOID"
    elif diffs:
        verdict = "FAIL_TEXT"
    elif any(R[s] is not None and R[s] < 1 - max(0.01, b(s)) for s in ("d0", "chat")):
        verdict = "REGRESS"
    elif R["pp8k"] is None:
        verdict = "VOID"; why.append("pp8k missing")
    elif b("pp8k") >= 0.015 and R["pp8k"] < 1 + 3 * b("pp8k"):
        verdict = "NOISY"
    elif R["pp8k"] >= 1 + max(0.025, b("pp8k")) and (R["pp32k"] is None or R["pp32k"] >= 1 - b("pp32k")):
        verdict = "PROMOTE"
    elif R["pp8k"] >= 1 + max(0.01, b("pp8k")):
        verdict = "RIDER"
    else:
        verdict = "NEUTRAL"
    med = {s: {a: (st.median([v[k] for k in v if k[0] == a and k[2] == s]) if any(k[0] == a and k[2] == s for k in v) else None)
               for a in ("S", "HC", "S_aa")} for s in SC}
    res = {"verdict": verdict, "why": why, "ratio": R, "band": B, "median_tps": med, "text_diffs": diffs, "unstable": unstable,
           "eng_hc": eng_hc, "eng_s": eng_s, "eng_md5_same": eng_md5_same, "op_ok": op_ok, "op_fuse": op_fuse, "gate_ok": gate_ok,
           "aa": S.get("aa"), "studio_argv_source": ((S.get("studio") or {}).get("q4") or {}).get("source"),
           "devices": S.get("devices"), "rocm": S.get("rocm"), "n_rows": len(rows), "not_run": S.get("not_run"), "warn": S.get("warn")}
    json.dump(res, open(os.path.join(out, "verdict193ci.json"), "w", encoding="utf-8"), indent=1)
    pc = lambda x: "-" if x is None else "%+.1f%%" % ((x - 1) * 100)  # noqa: E731
    f = lambda x: "-" if x is None else "%.1f" % x  # noqa: E731
    L = ["# o1 r155 row 193 (154a) on AMD CI gfx1151 Linux ROCm", "",
         "| cell | S t/s | HC t/s | S_aa t/s | HC vs S | A/A band |", "|---|---|---|---|---|---|"]
    for s in SC:
        L.append("| %s | %s | %s | %s | %s | %s |" % (s, f(med[s]["S"]), f(med[s]["HC"]), f(med[s]["S_aa"]), pc(R[s]),
                                                     "-" if B[s] is None else "%.2f%%" % (100 * B[s])))
    L += ["", "engagement HC %d / S %d (eng md5 same %s), op gate %s, op fusing lines (S, HC) %s, gate unit test %s" % (
        eng_hc, eng_s, eng_md5_same, op_ok, op_fuse, gate_ok),
        "text diffs %s, unstable (S != S_aa) %s, A/A %s, argv %s, rows %d" % (diffs, unstable, S.get("aa"), res["studio_argv_source"], len(rows)),
        "not run %s" % S.get("not_run"), "warn %s" % S.get("warn"), "", "VERDICT gfx1151/q4 %s %s" % (verdict, "; ".join(why))]
    open(os.path.join(out, "SUMMARY193CI.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
