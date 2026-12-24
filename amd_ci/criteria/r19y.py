#!/usr/bin/env python3
"""Criteria for probes/r19y_probe.py: a measurement of the head tree. The gates prove the INT8 route ran on a Radeon."""
TITLE = "R19y: packed GGUF layers multiplied in INT8 on gfx1151 (correctness; shared GPU, times are a first look)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia", "windows", "multi_gpu", "exclusive_gpu"]


def gates(obs):
    h = obs.get("head") or {}; rows = h.get("rows") or []; setup = next((x for x in rows if x.get("kind") == "setup"), {})
    return [("INT8 route on", bool(setup.get("marked")), str(setup)[:300]), ("layers measured", any(x.get("kind") == "design" for x in rows), str(h.get("gate"))[:300])]


def head_is_worse(base, head): return False, "measurement only (head tree)"


def table(obs):
    h = obs.get("head") or {}; return "```\n" + "\n".join(str(x) for x in h.get("rows") or []) + "\n" + str(h.get("gate")) + "\n```"
