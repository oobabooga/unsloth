"""Informational: seconds of the first step, compiled against uncompiled. Never judges a PR."""
from __future__ import annotations
TITLE = "Diagnostic: code that runs once per step, compiled against uncompiled, Windows + gfx1151"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["windows", "rocm", "gpu"]
def _head(obs): return obs.get("head") or {}
def gates(obs):
    h = _head(obs); return [("every run finished", h.get("rc") == 0 and any(x.startswith("ALLDONE") for x in h.get("lines", [])), str(h.get("tail", [])[-3:])[:400])]
def table(obs): return "\n".join(["| line |", "|---|"] + ["| " + x.replace("|", "/")[:700] + " |" for x in _head(obs).get("lines", [])])
def head_is_worse(base, head): return False, "informational"
