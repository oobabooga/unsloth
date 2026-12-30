#!/usr/bin/env python3
"""Criteria for probes/x3r_probe.py: a table per arm. Measurement: it passes when the arms ran and the RAM was really held."""
import re
TITLE = "FLUX.2 klein on Ryzen AI PCs with less RAM under Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return {f"{x['arm']}_{i}": x for i, x in enumerate((obs.get("head") or {}).get("runs") or [], 1)}
def ok(x): return not x.get("error") and all(not v.get("error") for v in x["steps"].values()) and bool((x["steps"].get("1") or {}).get("px"))
def pol(x): return (x["steps"].get("load") or {}).get("offload_policy")
def gates(obs):
    q = _runs(obs); h = obs.get("head") or {}
    return [("arms ran", bool(q), str(list(q))), ("own trees", (h.get("trees") or {}) == {"head": True, "base": False}, str(h.get("trees"))), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = []
    for k, x in q.items():
        if k[0] == "D" and not ok(x): why.append(f"{k}: " + (x.get("error") or "; ".join(f"{n}: {v['error'][:200]}" for n, v in x["steps"].items() if v.get("error"))))
        if k[1:].startswith("K65") and max([(v.get("mem") or {}).get("adapter_max") or 0 for v in x["steps"].values()] or [0]) > 32600: why.append(f"{k}: more than 32,600 MiB of GPU memory used")
    say = "; ".join(f"{k} {'ok' if ok(x) else 'FAILED'} {pol(x)}" for k, x in q.items())
    return bool(why), "; ".join(why) or say
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | adapter max | server private | commit max | limit first / last | pages out | lowest available RAM | result |", "|" + "---|" * 12]
    for k, x in _runs(obs).items():
        if x.get("error"): rows.append(f"| {k} | ERROR | {x['error'][:200]} " + "| " * 9 + "|")
        for n, v in x["steps"].items():
            m = next((z for z in reversed(v.get("meter") or []) if "s" in z), {}); w = v.get("mem") or {}; g = w.get
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {g('adapter_max', '')} | {g('max_private', '')} | {g('commit_max', '')} | {g('limit_first', '')} / {g('limit_last', '')} | {g('pages_out', '')} | {g('min_available', '')} | {str(v.get('error') or v.get('px') or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:260].replace('|', '/')} |")
    return "\n".join(rows)
