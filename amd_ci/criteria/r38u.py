#!/usr/bin/env python3
"""Criteria for probes/r38u_probe.py: a table per arm. Measurement: it passes when the arms ran and the RAM was really held."""
import re
TITLE = "Prompt enhancer without PyTorch on a Windows PC, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return {f"{x['arm']}_{i}": x for i, x in enumerate((obs.get("head") or {}).get("runs") or [], 1)}
def gates(obs):
    q = _runs(obs); return [("arms ran", bool(q), str(list(q))), ("the right code in each arm", ((obs.get("head") or {}).get("trees")) == {"head": True, "base": False}, str((obs.get("head") or {}).get("trees"))), ("before: the enhancer wrote a prompt", any("applied" in str(v.get("answer")) for x in q.values() if x["arm"][0] in "AB" for v in x["steps"].values()), ""), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]
def head_is_worse(base, head):
    why = [f"{k}: {x.get('error') or ''} {n}: {v.get('error', '')[:200]}" for k, x in _runs({"head": head}).items() if k[0] in "PDEFLAB" for n, v in (x["steps"] or {"no step": {}}).items() if v.get("error") or x.get("error") or not x["steps"].get("1", {}).get("px")]
    return bool(why), "; ".join(why) or "measured"
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | adapter max | server private | commit max | limit first / last | pages out | lowest available RAM | result |", "|" + "---|" * 12]
    for k, x in _runs(obs).items():
        if x.get("error"): rows.append(f"| {k} | ERROR | {x['error'][:200]} " + "| " * 9 + "|")
        for n, v in x["steps"].items():
            m = next((z for z in reversed(v.get("meter") or []) if "s" in z), {}); w = v.get("mem") or {}; g = w.get
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {g('adapter_max', '')} | {g('max_private', '')} | {g('commit_max', '')} | {g('limit_first', '')} / {g('limit_last', '')} | {g('pages_out', '')} | {g('min_available', '')} | {str(v.get('error') or v.get('px') or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:260].replace('|', '/')} |")
    return "\n".join(rows)
