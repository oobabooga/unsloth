#!/usr/bin/env python3
"""Criteria for probes/r23u_fix_probe.py: a measurement; the planted fault must be seen."""
TITLE = "Weights moved to RAM and back under memory pressure: rate, direction and three fixes, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _B(obs): return (obs.get("head") or {}).get("blocks") or []
def gates(obs): return [("planted fault seen", any(x["bad"] for b in _B(obs) if b["arm"] == "fault" for x in b["rounds"]), "")]
def head_is_worse(base, head): e = head.get("error"); return bool(e), e or "measurement"
def table(obs):
    L = ["| arm | cycle | rounds | damaged | tensors | swapped out MiB, mean | way back wrong |", "|" + "---|" * 7]
    for b in _B(obs):
        R = b["rounds"]; bad = [q for x in R for q in x["bad"]]; L.append(f"| {b['arm']} | {b.get('cycle')} | {len(R)} | {sum(bool(x['bad']) for x in R)} | {len(bad)} | {sum(x['delta']['pswpout'] for x in R) // max(1, len(R)) >> 8} | {sum(not q['ram_wrong_bytes'] for q in bad)} |")
    return "\n".join(L + ["", *(f"- speed {s['arm']}: {s.get('gb_per_s')}" for s in (obs.get("head") or {}).get("speed") or [])])
