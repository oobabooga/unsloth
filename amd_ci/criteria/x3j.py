#!/usr/bin/env python3
"""Criteria for probes/x3j_probe.py: every picture was made; how close it is gets judged from the pictures."""
TITLE = "Radeon 8060S: edits of very wide photos, main against the change"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; E = [(x["tree"], e) for x in R for e in x["shots"]]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("every server ran", bool(R) and not [x for x in R if x.get("error") or x.get("cut")], str([(x["tree"], x.get("error"), x.get("cut")) for x in R])),
            ("every request gave a picture", bool(E) and all(e.get("size") for _, e in E), str([(t, e["name"], e.get("error")) for t, e in E if not e.get("size")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs):
    d = (obs.get("head") or {}).get("differs") or {}
    return "\n".join(["| picture | tiles | moved by 4 px or more | median shift down / side | difference in place |", "|---|---|---|---|---|", *[f"| {k} | {v['tiles']} | {v['moved_tiles']} | {v['shift_down_px']} / {v['shift_side_px']} | {v['diff_at_place']} |" for k, v in d.items()]])
