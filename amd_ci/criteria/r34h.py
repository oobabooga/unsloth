#!/usr/bin/env python3
"""Criteria for probes/r34h_probe.py: every clip was made and ran the passes its arm stands for; the look is judged from the clips."""
TITLE = "Radeon 8060S: full LTX-2.5 with a distilled LoRA, two passes and one"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; C = [(x["arm"], c) for x in R for c in x["clips"]]; bad = []
    for arm, c in C:
        w, g, _ = map(int, c["size"].split("x")); want = [[w // 2, g // 2], [w, g]] if arm == "two" else [[w, g]]; f = c.get("fwd") or []; on = ["lora True" in l for l in f]
        if c.get("passes") != want: bad.append((arm, c["size"], c.get("passes")))
        if not f or (arm == "two" and on != [False] * (len(f) - 3) + [True] * 3) or (arm == "one" and not all(on)) or (arm == "plain" and any(on)): bad.append((arm, c["size"], "lora", sum(on), len(on)))
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no server failed", bool(R) and not [x for x in R if x.get("error")], str([(x["name"], x["error"][:200]) for x in R if x.get("error")])),
            ("every clip was made", len(C) == len((h.get("plan") or "").split(",")) and all(c.get("file") for _a, c in C), str(len(C))), ("every clip ran the passes of its arm", bool(C) and not bad, str(bad)[:400])]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
