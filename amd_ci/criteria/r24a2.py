#!/usr/bin/env python3
"""Criteria for probes/r24a2_probe.py: the arms are valid; the clips are scored elsewhere."""
TITLE = "R24a2: LTX-2.5 GGUF, 24 new clips on gfx1151: R = the 16-bit file, M = Q4 multiplied in 16 bits, P = Q4 multiplied in INT8"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; X = h.get("runs") or []; N = [x.get("noise") or {} for x in X]
    return [("24 clips per arm", bool(X) and all(sum(len(x["clips"]) for x in X if x["arm"] == k) == 24 for k in {x["arm"] for x in X}), str([(x["arm"], len(x["clips"]), x.get("error")) for x in X])),
            ("speed parts right", all(("gguf_int8_matmul" in ((x.get("status") or {}).get("speed_optims") or [])) == (x["arm"] == "P") for x in X), ""),
            ("same noise for a seed", bool(N) and all(not (n.get("own differs") or n.get("MISMATCH") or n.get("hook failed")) for n in N) and len(h.get("noise") or {}) == 44, str(N) + str(len(h.get("noise") or {})))]


def head_is_worse(base, head): return False, "clips are scored elsewhere"


def table(obs):
    h = obs.get("head") or {}; return "| start | arm | load s | clips s | peak MiB | speed parts |\n|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {[c['s'] for c in x.get('clips', [])]} | {max([c['used_mib'] for c in x.get('clips', [])] or [0])} | {(x.get('status') or {}).get('speed_optims')} {x.get('error') or ''} |" for x in h.get("runs") or [])
