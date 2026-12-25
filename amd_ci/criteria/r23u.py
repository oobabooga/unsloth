#!/usr/bin/env python3
"""Criteria for probes/r23u_probe.py: diagnostic; the machine was held, the checks can fail and ran; what was wrong is in the table."""
TITLE = "Weights that go card -> RAM -> card, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; s = h.get("stress") or []
    return [("every stress arm ran cycles", bool(s) and all(x.get("cycles") and x.get("selftest") for x in s), str([(x["arm"], x.get("cycles"), x.get("rc"), x.get("error")) for x in s])[:600]),
            ("swap was used", any(max(x.get("swapped_mib") or [0]) > 1000 for x in s), str([x.get("swapped_mib") for x in s])[:400])]
def head_is_worse(base, head): return False, "diagnostic"
def table(obs):
    h = obs.get("head") or {}; L = ["| arm | cycles | wrong cycles (cycle, way, tensors, words, host tensors) | swapped MiB | queues stopped ms |", "|" + "---|" * 5]
    for x in h.get("stress") or []: L.append(f"| {x['arm']} {x['mode']} | {x.get('cycles')} | {x.get('bad_cycles')} | {x.get('swapped_mib')} | {x.get('evicted_ms')} |")
    for x in h.get("real") or []: L.append(f"| real {x['arm']} | {len(x['pages'])} | {[(p.get('event'), p.get('c'), [(b['tensor'], b['pages'], b['holds']) for b in p.get('bad') or []][:4]) for p in x['pages'] if p.get('bad')]} | | |")
    return "\n".join(L)
