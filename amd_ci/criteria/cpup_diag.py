#!/usr/bin/env python3
"""Criteria (diagnostic): where the time of a CPU finetune goes. The table is the evidence, read by hand."""
from __future__ import annotations

TITLE = "CPU finetune profile"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["nvidia"]


def gates(obs):
    n = len((obs.get("head") or {}).get("results") or [])
    return [("head finished at least 2 arms", n >= 2, str(n))]


def head_is_worse(base, head):
    n = len((head or {}).get("results") or [])
    return n < 2, f"{n} arms, rc {(head or {}).get('rc')}"


def table(obs):
    return "\n\n".join(f"{n}\n\n```\n{(o or {}).get('log', '')[-6000:]}\n```" for n, o in obs.items() if isinstance(o, dict) and not n.startswith("_"))
