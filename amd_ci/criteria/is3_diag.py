#!/usr/bin/env python3
"""Diagnostic only (never judges): unsloth#22051 variant sweep on gfx1151. Pairs with probes/is3_probe.py."""
from __future__ import annotations

TITLE = "Diagnostic: #22051 fused CE garbage-gradient / page-fault bisect on gfx1151"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]


def state_is_fixed(name, obs):
    return None


def gates(obs):
    h = obs.get("head") or {}
    v = (h.get("summary") or {}).get("variants") or {}
    return [("head ran the variant sweep", bool(v), str(h.get("summary_error") or h.get("rc")))]


def table(obs):
    h = obs.get("head") or {}
    v = (h.get("summary") or {}).get("variants") or {}
    rows = ["| variant | rc | s | finished | steps | bad steps | stress bad | worst err | error |", "|" + "---|" * 9]
    for k, r in v.items():
        rows.append(f"| {k} | {r.get('rc')} | {r.get('seconds')} | {r.get('finished')} | {r.get('steps_done')} "
                    f"| {r.get('n_bad_steps')} {str(r.get('bad_steps'))[:300]} | {r.get('n_bad')} "
                    f"| {r.get('worst_grad_rel_err')} | {str(r.get('error'))[:200]} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    v = ((head or {}).get("summary") or {}).get("variants") or {}
    return False, "diagnostic only: " + ", ".join(f"{k} rc={r.get('rc')} bad={r.get('n_bad_steps', r.get('n_bad'))}"
                                                  for k, r in v.items())
