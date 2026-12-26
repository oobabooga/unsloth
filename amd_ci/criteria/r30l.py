#!/usr/bin/env python3
"""Criteria for probes/r30l_probe.py: every clip exists, the base refuses the file, strength 0 gives the clip without the LoRA."""
TITLE = "Radeon 8060S: few-step LoRAs on Wan 2.2 5B"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = {x["arm"]: x for x in h.get("runs") or []}; k = {(a, c["p"], c["tag"]): c for a, x in R.items() for c in x["clips"] if "file" in c}
    px = lambda *z: (k.get(z) or {}).get("px"); out = [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
        ("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))),
        ("no arm failed", bool(R) and not [x for x in R.values() if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R.values() if x.get("error")]))]
    if "B" in R: out.append(("the base refuses the LoRA", any("refused" in l for l in R["B"].get("loads", [])), str(R["B"].get("loads"))[-300:]))
    if "B" in R and "U" in R: out += [("strength 0 gives the clip without the LoRA", bool(px("B", 0, "plain20")) and px("B", 0, "plain20") == px("U", 0, "zero20"), str([px("B", 0, "plain20"), px("U", 0, "zero20")])), ("strength 1 again gives the same clip", bool(px("U", 0, "turbo4")) and px("U", 0, "turbo4") == px("U", 0, "back4"), "")]
    if "H" in R: out.append(("the LoRA brings its steps", [(k.get(("H", 0, t)) or {}).get("recorded", {}).get("steps") for t in ("turbo", "fast")] == [4, 3], ""))
    return out


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
