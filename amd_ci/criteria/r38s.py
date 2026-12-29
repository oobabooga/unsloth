#!/usr/bin/env python3
"""Seconds of a LoRA switched on and off on a compiled SDXL against a reload, and one published LoRA in Studio and in plain diffusers. Numbers only."""
TITLE = "Seconds of a LoRA switch, gfx1151"
MODE = "regression"
NEEDS = []
def gates(obs):
    h = obs.get("head") or {}
    return [("no error", not h.get("error") and len(h.get("sprite") or {}) == 4 and not any("error" in x for x in h["sprite"].values()), str([h.get("error"), h.get("sprite")])[-600:]), ("times taken", len(h.get("times") or {}) >= 6, "")]
def head_is_worse(base, head): return False, "numbers only"
def table(obs):
    h = obs.get("head") or {}
    return "\n".join(["| picture | seconds |", "|---|---|"] + [f"| {k} | {v} |" for k, v in (h.get("times") or {}).items()] + ["", str(h.get("sprite"))])
