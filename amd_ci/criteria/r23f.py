#!/usr/bin/env python3
"""Criteria for probes/r23f_probe.py: the arms are valid; the table has the times."""
TITLE = "R23f: LTX-2.3 distilled GGUF clips on gfx1151, base (M) against head (P); R = the 16-bit file"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _ok(x):
    if x["arm"] == "R": return len(x.get("clips") or []) == 8
    o = (x.get("status") or {}).get("speed_optims") or []
    return len(x.get("clips") or []) in (3, 8) and all(len(c["steps_at"]) == 8 for c in x["clips"]) and "compiled_dequant" in o and ("gguf_int8_matmul" in o) == (x["arm"] == "P")


def gates(obs):
    h = obs.get("head") or {}; runs = h.get("runs") or []
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every arm valid", len(runs) == 5 and all(map(_ok, runs)), str([(x["arm"], _ok(x), x.get("error")) for x in runs])[:400])]


def head_is_worse(base, head):
    m = {k: [c["s"] for x in head.get("runs") or [] if x["arm"] == k for c in x["clips"][1:]] for k in "RMP"}
    if not (m["M"] and m["P"]): return False, "no clips"
    g = sum(m["M"]) / len(m["M"]) / (sum(m["P"]) / len(m["P"])); return g < 0.97, f"later clips 16-bit {m['R']} main {m['M']} patch {m['P']} = {g:.2f}x"


def table(obs):
    h = obs.get("head") or {}; return "| start | arm | load s | clips s | peak MiB | speed parts |\n|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {[c['s'] for c in x.get('clips', [])]} | {max([c['used_mib'] for c in x.get('clips', [])] or [0])} | {(x.get('status') or {}).get('speed_optims')} {x.get('error') or ''} |" for x in h.get("runs") or [])
