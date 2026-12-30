#!/usr/bin/env python3
"""Criteria for probes/r39r2_probe.py: a table per arm. Measurement: it passes when the arms ran and the RAM was really held."""
import re
TITLE = "Pictures of the native engine with memory empty or full of cached files, Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return {f"{x['arm']}_{i}": x for i, x in enumerate((obs.get("head") or {}).get("runs") or [], 1)}
def gates(obs):
    q = _runs(obs); return [("arms ran", bool(q), str(list(q))), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for x in q.values() if x.get("small")), str({k: (x.get("ballast") or [])[-1:] for k, x in q.items()})[:900])]
def head_is_worse(base, head):
    why = [f"{k} {n}: {v.get('error', '')[:200]}" for k, x in _runs({"head": head}).items() for n, v in (x["steps"] or {"no step": {"error": "none"}}).items() if v.get("error") and "try" not in n and n + "_try2" not in x["steps"]] + [f"{k}: {x['error']}" for k, x in _runs({"head": head}).items() if x.get("error")]
    return bool(why), "; ".join(why) or "measured"
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | adapter max | server private | commit max | limit first / last | pages out | lowest available RAM | result |", "|" + "---|" * 12]
    for k, x in _runs(obs).items():
        if x.get("error"): rows.append(f"| {k} | ERROR | {x['error'][:200]} " + "| " * 9 + "|")
        for n, v in x["steps"].items():
            m = next((z for z in reversed(v.get("meter") or []) if "s" in z), {}); w = v.get("mem") or {}; g = w.get
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {g('adapter_max', '')} | {g('max_private', '')} | {g('commit_max', '')} | {g('limit_first', '')} / {g('limit_last', '')} | {g('pages_out', '')} | {g('min_available', '')} | {str(v.get('error') or ({z: v.get(z) for z in ('free_before', 'took', 'free_emptied', 'warm_gb', 'free', 'available')} if 'warm_gb' in v else 0) or (v.get('px') and v['px'] + f" free {v.get('free')}") or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:260].replace('|', '/')} |")
    return "\n".join(rows)


_old = table
def table(obs):
    import re
    rows = ["| arm | round | load s | picture 1 | 2 | 3 | load + first | freeing |", "|" + "---|" * 8]
    for k, x in _runs(obs).items():
        st = x.get("steps") or {}; ev = [l for l in x.get("events") or [] if "free_pages" in l]
        for n in (1, 2):
            l = next((v for q, v in st.items() if q.startswith(f"load{n}") and not v.get("error") and v.get("s") is not None), None); p = [(st.get(f"{n}{q}") or {}).get("s") for q in "abc"]
            if l and p[0]: rows.append(f"| {k} | {n} | {l['s']} | {p[0]} | {p[1]} | {p[2]} | {round(l['s'] + p[0], 1)} | {(ev[n - 1] if len(ev) >= n else 'nothing')[-260:].replace('|', '/')} |")
    return "\n".join(rows) + "\n\n" + _old(obs)
