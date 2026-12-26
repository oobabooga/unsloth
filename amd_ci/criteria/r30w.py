#!/usr/bin/env python3
"""Criteria for probes/r30w_probe.py."""
TITLE = "Radeon 8060S: speed LoRAs with norm and bias changes on image models"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = {x["arm"]: x for x in h.get("runs") or []}; k = {(a, c["p"], c["tag"]): c for a, x in R.items() for c in x["clips"]}
    px = lambda *z: (k.get(z) or {}).get("px"); out = [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
        ("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))),
        ("no arm failed", bool(R) and not [x for x in R.values() if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R.values() if x.get("error")]))]
    for a in ("QH", "KH", "IH"):
        if a not in R: continue
        if a != "IH": out.append((f"{a}: strength 0 is the picture without the LoRA", bool(px(a, 0, "plain8")) and px(a, 0, "plain8") == px(a, 0, "zero8"), str([px(a, 0, "plain8"), px(a, 0, "zero8")])))
        out.append((f"{a}: strength 1 again is the same picture", bool(px(a, 0, "lora8")) and px(a, 0, "lora8") == px(a, 0, "again8"), str([px(a, 0, "lora8"), px(a, 0, "again8")])))
    for a in ("QB", "KB"):
        if a in R: out.append((f"{a}: the base refuses the file", bool((k.get((a, 0, "refused")) or {}).get("refused")), str(k.get((a, 0, "refused")))[:300]))
    return out


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
