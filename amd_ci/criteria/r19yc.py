#!/usr/bin/env python3
"""Criteria for probes/r19yc_probe.py: the arms are valid; the table has the times."""
TITLE = "R19y: LTX-2.5 GGUF clips on gfx1151, main (M) against INT8 multiply (P), order M P P M"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _ok(x):
    o = (x.get("status") or {}).get("speed_optims") or []
    return len(x.get("clips") or []) == 3 and "compiled_dequant" in o and ("gguf_int8_matmul" in o) == (x["arm"] == "P")


def gates(obs):
    h = obs.get("head") or {}; runs = [x for x in h.get("runs") or [] if x["n"]]
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every arm valid", len(runs) == 4 and all(map(_ok, runs)), str([(x["arm"], _ok(x), x.get("error")) for x in runs])[:400])]


def head_is_worse(base, head):
    m = {k: [c["s"] for x in head.get("runs") or [] if x["n"] and x["arm"] == k for c in x["clips"][1:]] for k in "MP"}
    if not (m["M"] and m["P"]): return False, "no clips"
    g = sum(m["M"]) / len(m["M"]) / (sum(m["P"]) / len(m["P"])); return g < 0.97, f"later clips main {m['M']} patch {m['P']} = {g:.2f}x"


def table(obs):
    h = obs.get("head") or {}; return "| start | arm | load s | clips s | speed parts |\n|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {[c['s'] for c in x.get('clips', [])]} | {(x.get('status') or {}).get('speed_optims')} {x.get('error') or ''} |" for x in h.get("runs") or [])
