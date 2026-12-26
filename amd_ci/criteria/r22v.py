#!/usr/bin/env python3
"""Criteria for probes/r22v_probe.py: a table per arm. Measurement: it passes when the arms ran and the RAM was really held."""
import re
TITLE = "Image models on a Ryzen AI PC with 24 or 32 GB of RAM under Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return {f"{x['arm']}_{i}": x for i, x in enumerate((obs.get("head") or {}).get("runs") or [], 1)}
def gates(obs):
    q = _runs(obs); return [("arms ran", bool(q), str(list(q))), ("GPU memory held at the start", all(int(x.get("held") or 0) > 40000 for x in q.values() if "n" not in x["arm"].split("@")[-1]), str({k: (x.get("held"), str(x.get("holder"))[-90:]) for k, x in q.items()})[:900]), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]; cache = {k: next((re.search(r"driver cache (\S+)", m["check_error"]).group(1) for v in x["steps"].values() for m in v.get("meter") or [] if "driver cache" in str(m.get("check_error"))), x.get("driver_cache")) for k, x in q.items()}; return [("same driver cache on every arm", bool(q) and set(cache.values()) == {"64"}, str(cache)), ("arms ran", bool(q), str(list(q))), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]
def head_is_worse(base, head):
    why = [f"{k}: {x.get('error') or ''} {n}: {v.get('error', '')[:200]}" for k, x in _runs({"head": head}).items() if k[0] in "PDEFL" for n, v in x["steps"].items() if v.get("error") or x.get("error")]
    return False, "; ".join(why)[:1500] or "measured"
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | adapter max | server private | commit max | limit first / last | pages out | lowest available RAM | result |", "|" + "---|" * 12]
    for k, x in _runs(obs).items():
        if x.get("error"): rows.append(f"| {k} | ERROR | {x['error'][:200]} " + "| " * 9 + "|")
        for n, v in x["steps"].items():
            m = next((z for z in reversed(v.get("meter") or []) if "s" in z), {}); w = v.get("mem") or {}; g = w.get
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {g('adapter_max', '')} | {g('max_private', '')} | {g('commit_max', '')} | {g('limit_first', '')} / {g('limit_last', '')} | {g('pages_out', '')} | {g('min_available', '')} | {str(v.get('error') or v.get('px') or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:260].replace('|', '/')} |")
    return "\n".join(rows)
