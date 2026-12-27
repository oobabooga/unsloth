#!/usr/bin/env python3
"""Criteria for probes/r35gh_probe.py: every edit was made on both trees; the look is judged from the pictures."""
TITLE = "Radeon 8060S: pictures from photos, main against the change"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; E = [(x["tree"], e) for x in R for e in x["edits"]]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("every server ran", [x["tree"] for x in R] == ["g_base", "g_head", "f3", "zit"] and not [x for x in R if x.get("error") or x.get("cut")], str([(x["tree"], x.get("error"), x.get("cut")) for x in R])),
            ("every edit gave a picture", bool(E) and all(e.get("size") for _, e in E), str([(t, e["name"], e.get("error")) for t, e in E if not e.get("size")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
