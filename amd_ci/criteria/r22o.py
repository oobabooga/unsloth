#!/usr/bin/env python3
"""Criteria for probes/r22o_probe.py: every part ran; the numbers are judged by hand."""
TITLE = "MiniMax-H3 reference video encode on gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _s(o): return (o.get("head") or {}).get("steps") or []


def gates(obs): return [("every part ended without an error", bool(_s(obs)) and all(s["rc"] == 0 for s in _s(obs)), str([(s["cmd"], s["rc"]) for s in _s(obs)])[:800])]


def head_is_worse(base, head): return False, "numbers only"


def table(obs): return "\n".join(["```"] + [l[:400] for s in _s(obs) for l in s["lines"]] + ["```"])
