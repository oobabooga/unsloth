#!/usr/bin/env python3
"""Criteria for probes/r34m_probe.py: every picture was made and the option ran where it should; which is closer gets judged from the pictures."""
TITLE = "Radeon 8060S: Qwen-Image on the native engine with and without the length rule, next to PyTorch"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; on = [x for x in R if x["arm"] == "on"]; off = [x for x in R if x["arm"] == "off"]
    if h.get("plan") == "o": return [("the released engine draws the same picture with the unknown key and warns of nothing new", len(R) == 2 and bool(R[0].get("px")) and R[0].get("px") == R[1].get("px") and R[0].get("warn") == R[1].get("warn"), str([(x["arm"], x.get("px"), x.get("warn"), x.get("error")) for x in R] + [h.get("error"), h.get("build")]))]
    return [("the probe ended by itself", "min" in h and not h.get("error") and not h.get("cut"), str([h.get("error"), h.get("cut"), h.get("build")])), ("every run gave a picture", bool(R) and all(x.get("size") for x in R), str([(x["name"], x["arm"], x.get("error", "")[:200]) for x in R if not x.get("size")])),
            ("the option ran in its arm only, both read the noise file", bool(on) and all(x.get("option") and x.get("noise") for x in on) and all(not x.get("option") and x.get("noise") for x in off), str([(x["name"], x["arm"], x.get("option"), x.get("noise")) for x in on + off]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["| picture | arm | s | step | rule ms |", "|---|---|---|---|---|", *[f"| {x['name']} | {x['arm']} | {x.get('s')} | {x.get('step')} | {x.get('rule_ms')} |" for x in (obs.get("head") or {}).get("runs") or []]])
