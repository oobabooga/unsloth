#!/usr/bin/env python3
"""Criteria for probes/r21l_probe.py: seconds, card memory at the start of a picture and peak, first session against second."""
TITLE = "GGUF image models: first load against second load"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def gates(obs): q = _runs(obs); return [("metered", any("meter" in v for s in q.values() for v in s.values()), str(list(q)))]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = []
    for k, s in q.items():
        why += [f"{k} {n}: {v['error'][:200]}" for n, v in s.items() if v.get("error")]
        why += [f"{k} picture {i}: other pixels in the second session" for i in range(4) if (s.get(f"first_{i}") or {}).get("px") != (s.get(f"second_{i}") or {}).get("px")]
    return bool(why), "; ".join(why) or "every picture ran, same pixels in both sessions"
def table(obs):
    rows = ["| arm | step | s | on the card before | denoise | whole peak | result |", "|---|---|---|---|---|---|---|"]
    for k, s in _runs(obs).items():
        for n, v in s.items():
            m = (v.get("meter") or [{}])[-1]; p = m.get("peak_mib") or {}
            rows.append(f"| {k} | {n} | {m.get('s') or v.get('s')} | {m.get('at_start_mib', '')} | {p.get('denoise', '')} | {max(p.values()) if p else ''} | {(v.get('error') or v.get('px') or v.get('offload_policy') or v.get('skipped') or '')[:150].replace('|', '/')} |")
    return "\n".join(rows)
