#!/usr/bin/env python3
"""Criteria for probes/bz_probe.py."""
import re
TITLE = "Rehearsal of the RTX 5090 bundle bz on AMD Windows"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _s(obs): return {x["name"]: x for x in (obs.get("head") or {}).get("steps") or []}


def gates(obs):
    s = _s(obs); t = lambda k: (s.get(k) or {}).get("text", "")
    return [("every step ended with 0", len(s) == 8 and all(x["rc"] == 0 for x in s.values()), str({k: x["rc"] for k, x in s.items()})),
            ("helper check has a verdict", "hash diff: []" in t("helper"), ""), ("no arm of sac3 was void", "VERDICT PYTHON HELPER" in t("sac3") and "VOID" not in t("sac3"), ""), ("r22r reached its end", "R22R_DONE rc 0" in t("r22r"), "")]


def head_is_worse(base, head): return False, "; ".join(f"{x['name']} rc {x['rc']} {x['min']} min" for x in head.get("steps") or [])


def table(obs):
    keep = re.compile(r"^(VERDICT|SUM|NOISE|VOID|SETUP|MICRO|GAIN|SAME|=== |KERNEL)", re.M)
    return "\n".join("- " + k + ": " + l[:400] for k, x in _s(obs).items() for l in x["text"].splitlines() if keep.match(l))
