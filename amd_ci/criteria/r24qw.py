#!/usr/bin/env python3
"""Criteria for probes/r24q_probe.py: the arms are valid; the table has the times."""
TITLE = "R24q: LTX-2.5 on gfx1151, Windows: M / P = GGUF without / with INT8 attention, N / Q = the INT8 file without / with it"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
LINE = "unsloth_int8 on 48 attention modules"


def _ok(x):
    st = x.get("status") or {}; o = st.get("speed_optims") or []; on = any(LINE in e for e in x.get("events") or []); at = st.get("attention_backend")
    if x.get("error") or len(x.get("clips") or []) < 2 or ("gguf_int8_matmul" in o) != (x["arm"] in "MP"): return False
    return on and at == "unsloth_int8" if x["arm"] in "PQ" else not on and at != "unsloth_int8"


def gates(obs):
    h = obs.get("head") or {}; runs = h.get("runs") or []
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every arm valid", len(runs) >= 2 and all(map(_ok, runs)), str([(x["arm"], _ok(x), (x.get("status") or {}).get("attention_backend"), x.get("error")) for x in runs])[:900])]


def head_is_worse(base, head):
    m = {k: [c["s"] for x in head.get("runs") or [] if x["arm"] == k for c in x["clips"][1:]] for k in "MPNQ"}; s = []; bad = False
    for n, b, h in (("GGUF", "M", "P"), ("INT8 file", "N", "Q")):
        if m[b] and m[h]: g = 1 - (sum(m[h]) / len(m[h])) / (sum(m[b]) / len(m[b])); bad |= g < 0; s.append(f"{n} later clips {m[b]} -> {m[h]}: {g:.1%} shorter")
    return bad, "; ".join(s) or "no clips"


def table(obs):
    h = obs.get("head") or {}; return "| start | arm | load s | clips s | peak MiB | attention | speed parts |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {[c['s'] for c in x.get('clips', [])]} | {max([c['used_mib'] for c in x.get('clips', [])] or [0])} | {(x.get('status') or {}).get('attention_backend')} | {(x.get('status') or {}).get('speed_optims')} {x.get('error') or ''} |" for x in h.get("runs") or [])
