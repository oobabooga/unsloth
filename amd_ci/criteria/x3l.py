#!/usr/bin/env python3
"""Criteria for probes/x3l_probe.py: every picture was made; how close it is gets judged from the pictures."""
TITLE = "Radeon 8060S: one LoRA under several kinds of layer names, main against the change"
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
    return "\n".join(["| run | mean difference to no LoRA (of 255) | to the same LoRA with dotted names |", "|---|---|---|", *[f"| {k} | {v.get('off')} | {v.get('dots')} |" for k, v in d.items()]])
