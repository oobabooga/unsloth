#!/usr/bin/env python3
"""Criteria for probes/r26u_probe.py: a measurement; it says whether every part ran and whether the change was active only in its own tree."""
TITLE = "Radeon 8060S: LTX-2.5 Guidance and the sound"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; A = {x["arm"]: x for x in R}
    first = lambda n: ((A.get(n) or {}).get("clips") or [{}])[0].get("px")
    snd = lambda n, g: sorted({z.get("audio") for z in (A.get(n) or {}).get("renders") or [] if z.get("guidance") == g})
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("the probe ended by itself", bool(R) and not h.get("error") and "min" in h, str(h.get("error"))),
            ("every arm ran", bool(R) and not [x for x in R if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R if x.get("error")])),
            ("nothing was fetched in a timed arm", not [x for x in R if x["arm"][-1] != "0" and x.get("fetched_mib", 0) > 8], ""),
            ("the sound guidance differs as planned", snd("DB1", 3.0) == [1.0] and snd("DH1", 3.0) == [3.0] and snd("VB1", 1.0) == [7.0] and snd("VH1", 1.0) == [1.0], str([snd("DB1", 3.0), snd("DH1", 3.0), snd("VB1", 1.0), snd("VH1", 1.0)])),
            ("default clips are the same", bool(first("DB1")) and first("DB1") == first("DH1") and bool(first("VB1")) and first("VB1") == first("VH1"), str([first(n) for n in ("DB1", "DH1", "VB1", "VH1")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
