#!/usr/bin/env python3
"""Criteria for probes/zref_probe.py: eight pictures were made in 16-bit."""
TITLE = "Z-Image-Turbo reference pictures in 16-bit, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs): h = obs.get("head") or {}; return [("no error", not h.get("error"), str(h.get("error"))), ("one starting noise", len(h.get("noise") or []) == 1, str(h.get("noise")))]
def head_is_worse(base, head): n = len((head or {}).get("pics") or {}); return n != 8, f"{n} of 8 pictures"
def table(obs): return "\n".join(["| picture | s | pixels |", "|---|---|---|"] + [f"| {k} | {v['s']} | {v['px']} |" for k, v in ((obs.get("head") or {}).get("pics") or {}).items()])
