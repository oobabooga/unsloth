#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b87summ.py OUT: VERDICT.md + verdict.json for row 87 (a2 r20 20-ink-vk-indexed), phase a or b (from b87_status.json).

Phase a rules
- VOID: gate failed; a launch did not run its planned n_ctx (on 1048576, unset/zero = the gate's unset -c); a metric's A/A band
  (median over rounds of |zero/unset - 1|, floor 0.5%) is over 2%; or zero text != unset text (nondeterministic harness).
- FAIL: any allocation / device-lost error in a server log; on text != unset text in a cell where zero == unset (d0, d16k, chat
  turns); an 8K/16K probe that is neither token-identical nor within KLD max(1e-3, 2x the zero arm's); a speed LOSS
  (on/unset median below 1 - max(band, 2%)) on pp8k, d0, d16k decode, d16k TTFT (inverted) or chat.
- PASS: none of the above and every metric FLAT.
Phase b rules (the on arm's deep fill)
- FAIL: no server, request error, server died, or an allocation / device-lost error; noted as PREEXISTING-RANGE when the failing
  depth is below the stock Auto context (the stock plan reaches that depth too).
- PASS_1M: depth >= 90% of 1,048,576 and the needle recall is correct.  PARTIAL: crossed the stock context, recall correct.
- INCONCLUSIVE: the budget ended before the stock context was crossed (no error).
"""
import json, os, statistics as stt, sys

ON_CTX = 1048576
METRICS = [("pp8k", "pp8k", "srv_pp", False), ("d0", "d0", "srv_dec", False), ("d16k", "d16k", "srv_dec", False),
           ("d16k_ttft", "d16k", "ttft", True), ("chat", "chat", "srv_dec", False)]


def load_rows(O):
    p = os.path.join(O, "bench", "ink", "rows.jsonl")
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []


def metric(rows, arm, rnd, scen, key):
    v = [r.get(key) for r in rows if r.get("arm") == arm and r.get("round") == rnd and r.get("scen") == scen and r.get("status") == "ok"
         and r.get(key) is not None]
    return stt.mean(v) if v else None


def texts(rows, arm, rnd):
    return {(r["scen"], r.get("turn", 0)): r.get("sha") for r in rows if r.get("arm") == arm and r.get("round") == rnd and r.get("status") == "ok"
            and r.get("scen") in ("d0", "d16k", "chat")}


def srv_ctx(O, arm, rnd):
    import re
    p = os.path.join(O, "bench", "ink", "srv_%s_r%d.log" % (arm, rnd))
    if not os.path.exists(p):
        return None, []
    t = open(p, encoding="utf-8", errors="replace").read()
    c = re.findall(r"llama_context: n_ctx\s+=\s+(\d+)", t)
    errs = re.findall(r"ErrorOutOfDeviceMemory|ErrorOutOfHostMemory|ErrorDeviceLost|DEVICE_LOST|failed to allocate|out of memory|GGML_ASSERT|bad_alloc", t, re.I)
    return (int(c[0]) if c else None), sorted(set(errs))


def phase_a(st, O):
    v = {"phase": "a", "reasons": [], "metrics": {}, "text": {}, "acc": {}, "engagement": {}}
    if not st.get("gate_ok"):
        v["verdict"] = "VOID"; v["reasons"].append("engagement gate failed: %s" % (st.get("gate") or {}).get("why")); return v
    rows = load_rows(O)
    rounds = sorted({r["round"] for r in rows if "round" in r})
    unset_ctx = int(st["gate"]["unset_ctx"])
    void, fail = False, False
    for rnd in rounds:
        for arm, want in (("unset", unset_ctx), ("on", ON_CTX), ("zero", unset_ctx)):
            c, errs = srv_ctx(O, arm, rnd)
            v["engagement"]["%s_r%d" % (arm, rnd)] = c
            if c != want:
                void = True; v["reasons"].append("%s r%d ran n_ctx %s, planned %s" % (arm, rnd, c, want))
            if errs:
                fail = True; v["reasons"].append("%s r%d allocation/device errors %s" % (arm, rnd, errs))
    for name, scen, key, inv in METRICS:
        on_r, aa_r = [], []
        for rnd in rounds:
            u, o, z = (metric(rows, a, rnd, scen, key) for a in ("unset", "on", "zero"))
            if u and o and z:
                on_r.append((u / o) if inv else (o / u)); aa_r.append((u / z) if inv else (z / u))
        if not on_r:
            void = True; v["reasons"].append("%s: no paired rounds" % name); continue
        band = max(0.005, stt.median([abs(x - 1) for x in aa_r]))
        ratio = stt.median(on_r)
        cls = "VOID" if band > 0.02 else ("FLAT" if ratio >= 1 - max(band, 0.02) else "LOSS")
        v["metrics"][name] = {"on_over_unset": round(ratio, 4), "rounds": [round(x, 4) for x in on_r], "band": round(band, 4), "class": cls}
        if cls == "VOID":
            void = True; v["reasons"].append("%s A/A band %.1f%% > 2%%" % (name, band * 100))
        if cls == "LOSS":
            fail = True; v["reasons"].append("%s on/unset %.3f below 1 - max(band, 2%%)" % (name, ratio))
    nd, bad = 0, 0
    for rnd in rounds:
        tu, to, tz = texts(rows, "unset", rnd), texts(rows, "on", rnd), texts(rows, "zero", rnd)
        for cell, sha in tu.items():
            if tz.get(cell) != sha:
                nd += 1
            elif to.get(cell) != sha:
                bad += 1; v["reasons"].append("text differs on vs unset at r%d %s (zero identical)" % (rnd, cell))
    v["text"] = {"zero_vs_unset_diff": nd, "on_vs_unset_diff": bad}
    if nd:
        void = True; v["reasons"].append("A/A text differs in %d cells (nondeterministic)" % nd)
    if bad:
        fail = True
    acc = (st.get("acc") or {}).get("cmp") or {}
    for k in ("p8k", "p16k"):
        on, z = acc.get("on_" + k) or {}, acc.get("zero_" + k) or {}
        ok = on.get("text_identical") or (on.get("kl_mean") is not None and on.get("first_div") is None
                                          and on["kl_mean"] <= max(1e-3, 2 * (z.get("kl_mean") or 0)))
        v["acc"][k] = {"on": {x: on.get(x) for x in ("text_identical", "first_div", "kl_mean", "kl_max", "dlogprob_max", "ref_margin_at_div", "err")},
                       "zero": {x: z.get(x) for x in ("text_identical", "first_div", "kl_mean")}, "ok": bool(ok)}
        if not on:
            void = True; v["reasons"].append("acc %s missing" % k)
        elif not ok:
            fail = True; v["reasons"].append("acc %s: not identical and KLD over the bar" % k)
    for arm, s in ((st.get("acc") or {}).get("srv") or {}).items():
        if s and s.get("alloc_errors"):
            fail = True; v["reasons"].append("acc %s allocation errors %s" % (arm, s["alloc_errors"]))
    v["verdict"] = "FAIL" if fail else ("VOID" if void else "PASS")
    return v


def phase_b(st, O):
    v = {"phase": "b", "reasons": []}
    if not st.get("gate_ok"):
        v["verdict"] = "VOID"; v["reasons"].append("engagement gate failed"); return v
    f = st.get("fill") or {}
    unset_ctx = int(st["gate"]["unset_ctx"])
    depth = f.get("depth") or max([s.get("depth") or 0 for s in f.get("steps", [])] or [0])
    srv = f.get("srv") or {}
    v.update({"depth": depth, "unset_ctx": unset_ctx, "n_ctx": srv.get("n_ctx"), "recall": f.get("recall"), "steps": len(f.get("steps", [])),
              "avail_min_mib": f.get("avail_min_mib"), "gpu_ded_max_mib": f.get("gpu_ded_max_mib"), "stop_reason": f.get("stop_reason"),
              "prefix_reuse_lost_at": f.get("prefix_reuse_lost_at"), "compute_buffers": srv.get("compute_buffers")})
    bad = f.get("status") in ("no_server", "request_error") or srv.get("alloc_errors") or not f.get("alive_end", True)
    if (srv.get("n_ctx") or [None])[0] != ON_CTX and f.get("status") != "no_server":
        v["verdict"] = "VOID"; v["reasons"].append("server n_ctx %s, planned %d" % (srv.get("n_ctx"), ON_CTX)); return v
    if bad:
        v["verdict"] = "FAIL"
        v["reasons"].append("status %s, alloc errors %s, alive %s at depth %s" % (f.get("status"), srv.get("alloc_errors"), f.get("alive_end"), depth))
        if depth < unset_ctx:
            v["reasons"].append("PREEXISTING-RANGE: failed below the stock Auto context %d" % unset_ctx)
        return v
    rec = bool((f.get("recall") or {}).get("ok"))
    if depth >= 0.9 * ON_CTX and rec:
        v["verdict"] = "PASS_1M"
    elif depth > unset_ctx and rec:
        v["verdict"] = "PARTIAL"; v["reasons"].append("crossed the stock context %d, stopped at %d (%s)" % (unset_ctx, depth, f.get("stop_reason")))
    elif depth > unset_ctx:
        v["verdict"] = "FAIL"; v["reasons"].append("needle recall wrong at depth %d" % depth)
    else:
        v["verdict"] = "INCONCLUSIVE"; v["reasons"].append("budget ended at depth %d, below the stock context %d" % (depth, unset_ctx))
    return v


def main(O):
    st = json.load(open(os.path.join(O, "b87_status.json"), encoding="utf-8"))
    v = phase_b(st, O) if st.get("phase") == "b" else phase_a(st, O)
    v["gate"] = st.get("gate"); v["notes"] = st.get("notes")
    json.dump(v, open(os.path.join(O, "verdict.json"), "w", encoding="utf-8"), indent=1)
    md = ["# Row 87 (a2 r20 20-ink-vk-indexed) phase %s: **%s**" % (v["phase"], v["verdict"]), ""]
    md += ["- %s" % r for r in v["reasons"]] or ["- no failing rule"]
    md += ["", "```", json.dumps({k: x for k, x in v.items() if k not in ("reasons",)}, indent=1)[:12000], "```"]
    open(os.path.join(O, "VERDICT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:40]))
    return v


if __name__ == "__main__":
    main(sys.argv[1])
