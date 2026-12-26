#!/usr/bin/env python3
"""Criteria for probes/r28x_probe.py: a measurement; it says whether every part ran and whether the change was active only in its own tree."""
TITLE = "Radeon 8060S: distilled LTX-2.5 with a negative prompt"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    def second(tree):   # rows per step of the second pass, guided clips
        return sorted({tuple(z["rows"][-3:]) for x in R if x["arm"][1] == tree for z in x.get("renders") or [] if z.get("guidance") == 3.0})
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("the probe ended by itself", bool(R) and not h.get("error") and "min" in h, str(h.get("error"))),
            ("every arm ran", bool(R) and not [x for x in R if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R if x.get("error")])),
            ("nothing was fetched in a timed arm", not [x for x in R if x["arm"][-1] != "0" and x.get("fetched_mib", 0) > 8], ""),
            ("the second pass has two rows before and one after", second("B") == [(2, 2, 2)] and second("H") == [(1, 1, 1)], str([second("B"), second("H")])),
            ("every clip has its scores", bool(R) and not h.get("score_error") and all("clip" in k for x in R for k in x["clips"]), str(h.get("score_error"))),
            ("eight prompts were chosen before anything was compared", len(h.get("chosen") or []) == 8, str([h.get("chosen"), h.get("clear")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
