#!/usr/bin/env python3
"""Criteria for probes/r32b_probe.py: the picture tools ran."""
TITLE = "Pictures without PyTorch on integrated graphics: weights offloaded or resident, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    h = obs.get("head") or {}; s = h.get("steps") or {}
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-500:]), ("no PyTorch in the installation", h.get("torch") is False, str(h.get("torch"))), ("pictures were made", sum("make_s" in v for v in s.values()) >= 4 and not any(v.get("error") for v in s.values()), str({k: v.get("error") for k, v in s.items() if v.get("error")})[:900])]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    h = obs.get("head") or {}; o = ["| step | s | result |", "|---|---|---|"]
    for k, v in (h.get("steps") or {}).items():
        c = v.get("clip") or {}; o.append(f"| {k} | {v.get('s')} | {str(v.get('error') or {q: c.get(q) for q in ('w', 'h', 'make_s', 'record') if q in c} or {q: w for q, w in v.items() if q not in ('s', 'mem', 'progress')})[:260].replace('|', '/')} |")
    return "\n".join(o)
