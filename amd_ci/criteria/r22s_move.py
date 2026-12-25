#!/usr/bin/env python3
"""Criteria for probes/r22s_move_probe.py: a measurement; the planted fault must be seen, the pressure rounds must swap."""
TITLE = "Weights moved to RAM and back under memory pressure, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _R(obs): return (obs.get("head") or {}).get("rounds") or []
def gates(obs):
    R = _R(obs); return [("planted fault seen", any(x["bad"] for x in R if x["arm"] == "fault"), ""), ("plain rounds swapped", any(x["swapout_mib"] > 500 for x in R if x["arm"] == "plain"), str([x["swapout_mib"] for x in R]))]
def head_is_worse(base, head):
    e = head.get("error"); return bool(e), e or "measurement"
def table(obs):
    L = ["| round | arm | swapped out MiB | to RAM s | to card s | lowest available | tensors wrong | bytes wrong | wrong in RAM |", "|" + "---|" * 9]
    return "\n".join(L + [f"| {x['n']} | {x['arm']} | {x['swapout_mib']} | {x['to_ram_s']} | {x['to_card_s']} | {x['low']['available']} | {len(x['bad'])} | {sum(b['bytes'] for b in x['bad'])} | {len(x.get('wrong_in_ram') or [])} |" for x in _R(obs)])
