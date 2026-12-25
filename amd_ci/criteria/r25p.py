#!/usr/bin/env python3
"""Criteria for probes/r25p_probe.py: the arms are valid; the table has the times."""
TITLE = "R25p: distilled LTX-2.3 GGUF clips on gfx1151, base (M) against head (P, INT8 attention); K = base with flash attention; R = the 16-bit file"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
LINE = "unsloth_int8 on 48 attention modules"


def _ok(x):
    st = x.get("status") or {}; o = st.get("speed_optims") or []; at = st.get("attention_backend"); on = any(LINE in e for e in x.get("events") or [])
    if x.get("error") or not x.get("clips") or "compiled_dequant" not in o: return False
    if ("gguf_int8_matmul" in o) != (x["arm"] != "R"): return False
    return {"P": on and at == "unsloth_int8", "K": not on and at == "flash"}.get(x["arm"], not on and at in (None, "native"))


def gates(obs):
    h = obs.get("head") or {}; runs = [x for x in h.get("runs") or [] if x.get("clips") or x.get("error")]
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every arm valid", len(runs) in (4, 5) and all(map(_ok, runs)), str([(x["arm"], _ok(x), (x.get("status") or {}).get("attention_backend"), x.get("error")) for x in runs])[:600])]


def head_is_worse(base, head):
    m = {k: [c["s"] for x in head.get("runs") or [] if x["arm"] == k for c in x["clips"][1:] if c.get("size") == "768x512"] for k in "RMKP"}
    if not (m["M"] and m["P"]): return False, "no clips"
    g = 1 - (sum(m["P"]) / len(m["P"])) / (sum(m["M"]) / len(m["M"])); return g < 0.0, f"later clips 16-bit file {m['R']} main {m['M']} flash {m['K']} patch {m['P']}: patch {g:.1%} shorter"


def table(obs):
    h = obs.get("head") or {}; return "| start | arm | load s | clips s | peak MiB | attention | speed parts |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {[c['s'] for c in x.get('clips', [])]} | {max([c['used_mib'] for c in x.get('clips', [])] or [0])} | {(x.get('status') or {}).get('attention_backend')} | {(x.get('status') or {}).get('speed_optims')} {x.get('error') or ''} |" for x in h.get("runs") or [])
