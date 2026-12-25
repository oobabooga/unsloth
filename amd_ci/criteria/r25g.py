#!/usr/bin/env python3
"""Criteria for probes/r25g_probe.py: a measurement, no verdict; it only says whether every part ran."""
TITLE = "Radeon 8060S: LTX-2.5 with a LoRA on the hosted INT8 model"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("Studio's own PEFT and transformers", bool(h.get("versions_pinned")) and all((h.get("versions") or {}).get(k) == v for k, v in h["versions_pinned"].items()), str(h.get("versions"))),
            ("the probe ended by itself", bool(R) and not h.get("error") and "min" in h, str(h.get("error"))),
            ("every arm ran", bool(R) and not [x for x in R if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R if x.get("error")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
