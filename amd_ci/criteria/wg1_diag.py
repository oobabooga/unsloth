#!/usr/bin/env python3
"""Criteria (diagnostic): Muon distributed_ns split bitwise parity on this OS. Informational."""
from __future__ import annotations
import json

TITLE = "WG1: Muon distributed_ns gloo split vs single process (CPU), batch / thread / alignment diagnostics"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["cpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} ran bmm diag", "threads" in (o.get("bmm") or {}), str((o.get("bmm") or {}).get("tail", ""))[-200:]))
        out.append((f"{name} ran tests", bool(o.get("tests")), ""))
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
        for k, v in (o.get("tests") or {}).items():
            rows.append(f"- tests {k}: rc={v.get('rc')} {v.get('summary')}")
        for k, v in (o.get("trace") or {}).items():
            rows.append(f"- trace {k}: rows={v.get('rows')} n_inputs={v.get('n_inputs')} same_input_diff_output={len(v.get('same_input_diff_output') or [])} owned_only_inputs={len(v.get('inputs_owned') or [])}")
        b = o.get("bmm") or {}
        for t in [k for k in b if k.startswith("threads_")]:
            rows.append(f"- bmm {t}: " + json.dumps(b[t])[:3000])
    return "\n".join(rows)
