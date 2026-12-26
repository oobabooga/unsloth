#!/usr/bin/env python3
"""Criteria for probes/r30k_probe.py: a measurement; the look is judged from the clips."""
TITLE = "Radeon 8060S: the full LTX-2.3 model at 40 / 4 and 30 / 4"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = {x["arm"]: x for x in h.get("runs") or []}; ks = {(k["p"], k["tag"]): k for x in R.values() for k in x["clips"] if "file" in k}
    n = ks.get((0, "none")) or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))),
            ("no arm failed", len(R) == 2 and not [x for x in R.values() if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R.values() if x.get("error")])),
            ("every clip has the steps and guidance it asked for", bool(ks) and all([k["recorded"]["steps"], k["recorded"]["guidance"]] == k["asked"] for k in ks.values() if k["asked"][0]), ""),
            ("without a setting the change runs 30 / 4 and gives the same pixels", (n.get("recorded") or {}).get("steps") == 30 and n.get("px") == (ks.get((0, "s30g4")) or {}).get("px"), str(n.get("recorded")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
