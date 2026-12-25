#!/usr/bin/env python3
"""Criteria for probes/bzr_probe.py."""
import re
TITLE = "Rehearsal of part 2 (first picture after a start) of the RTX 5090 bundle bz on AMD Windows"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _s(obs): return {x["name"]: x for x in (obs.get("head") or {}).get("steps") or []}


def gates(obs):
    s = _s(obs); t = lambda k: (s.get(k) or {}).get("text", ""); rc = {k: x["rc"] for k, x in s.items()}; R = t("r22r")
    return [("tree and patch are in place", all(rc.get(k) == 0 for k in ("clone", "checkout", "apply")), str(rc)),
            ("an empty cache stops the part without a download", rc.get("missing") == 3 and "FILES MISSING 0 of" in t("missing"), t("missing")[:300]),
            ("files fetched one after the other", rc.get("get") == 0 and "FILES OK" in t("get"), t("get")[-300:]),
            ("r22r reached its end", rc.get("r22r") == 0 and "R22R_DONE rc 0" in R, ""),
            ("nine starts have a row, none without", len(re.findall(r"^ROW ", R, re.M)) == 9 and "NO ROW" not in R, str(len(re.findall(r"^ROW ", R, re.M)))),
            ("both gains and one set of pixels", "GAIN page open" in R and "GAIN API only" in R and "SAME PIXELS True" in R, ""),
            ("no start wrote a ref", (obs.get("head") or {}).get("refs") == ["main"], str((obs.get("head") or {}).get("refs")))]


def head_is_worse(base, head): return False, "; ".join(f"{x['name']} rc {x['rc']} {x['min']} min" for x in head.get("steps") or [])


def table(obs):
    keep = re.compile(r"^(FILES|COMMIT|HF_ENDPOINT|model_info|HUB|ROW|NO ROW|TABLE|GAIN|SAME|=== |LOAD)")
    return "\n".join("- " + k + ": " + l[:700] for k, x in _s(obs).items() for l in x["text"].splitlines() if keep.match(l))
