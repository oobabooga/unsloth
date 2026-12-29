#!/usr/bin/env python3
"""Criteria for probes/r30p_probe.py: a table per arm; on the small PC main refuses what the change renders, without swap, with the pictures of the whole machine."""
TITLE = "Pictures without PyTorch on a 16 GB Linux PC, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
PICS = ("1", "2", "3", "3_again", "4", "large")
def _runs(obs): return {f"{x['arm']}_{i}": x for i, x in enumerate((obs.get("head") or {}).get("runs") or [], 1)}
def gates(obs):
    q = _runs(obs); return [("arms ran", bool(q), str(list(q))), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]
def head_is_worse(base, head):
    why = [f"{k}: {x.get('error') or ''} {n}: {v.get('error', '')[:200]}" for k, x in _runs({"head": head}).items() if k[0] in "PDEFL" for n, v in (x["steps"] or {"no step": {}}).items() if v.get("error") or x.get("error") or not x["steps"].get("1", {}).get("px")]
    return bool(why), "; ".join(why) or "measured"
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | pool used | server RAM | engine anon | lowest available RAM | swapped out | result |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in _runs(obs).items():
        for n, v in x["steps"].items():
            m = (v.get("meter") or [{}])[-1]; w = v.get("mem") or {}
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {w.get('max_gtt', '')} | {w.get('max_anon', '')} | {w.get('engine_RssAnon', '')} | {w.get('min_available', '')} | {w.get('swapped_out_pages', '')} | {str(v.get('error') or v.get('px') or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:150].replace('|', '/')} |")
    return "\n".join(rows)
