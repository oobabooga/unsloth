#!/usr/bin/env python3
"""Criteria (diagnostic): Muon FSDP2 row shard bitwise parity on this OS. Informational."""
from __future__ import annotations
import json

TITLE = "WG2: Muon FSDP2 owner row shards vs single process (CPU gloo), per weight add diagnostics"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["cpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} ran trace", "r0_json" in (o.get("trace2") or {}), str(o.get("trace"))[-300:]))
        out.append((f"{name} ran tests", True, ""))
    return out


def base_shows_defect(base):
    return False


def head_is_fixed(head):
    return True


def state_is_fixed(name, obs):
    return True


def head_is_worse(base, head):
    return False, "diagnostic"


def table(obs):
    rows = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        rows.append(f"\n### {name}\n")
        t = o.get("tests") or {}
        rows.append("- adamw: " + json.dumps(o.get("adamw"))[:4000])
        rows.append(f"- tests: rc={t.get('rc')} {t.get('summary')}")
        for k, v in [(k2, v2) for t in ("trace", "trace2", "trace3", "trace4") for k2, v2 in (o.get(t) or {}).items()]:
            rows.append(f"- {k}: " + json.dumps(v)[:6000])
    return "\n".join(rows)
