#!/usr/bin/env python3
"""Criteria (diagnostic): where does Unsloth block compile's first training step go on ROCm gfx1151?
Code-identical states; base g_on vs head g_on is the A/A pair. Informational: green once every arm reported."""
from __future__ import annotations
import statistics

TITLE = "gfx1151: ROCm fla autotune narrowing + packed-first GDN self-check, base vs head (Qwen3.5-0.8B LoRA)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _cells(o)
        out.append((f"{name} ran arms", bool(cs), str(sorted(cs))))
        for m, c in cs.items():
            f = str(c.get("unsloth_file") or "")
            out.append((f"{name}/{m} imported the state's unsloth", bool(f) and f.startswith(str(o.get("checkout"))),
                        f or str(c.get("error"))[:200]))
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
    rows = ["| state | arm | stage | load s | step1 s | steady median s | steps | selfcheck compiles n/s | step1 compiles n/s | lora sha | losses | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for m, c in _cells(obs.get(name)).items():
            st = c.get("step_s") or []
            cm = c.get("compiles") or {}
            f = lambda k: f"{(cm.get(k) or {}).get('n')}/{(cm.get(k) or {}).get('s')}"
            steady = statistics.median(st[1:]) if len(st) > 1 else None
            rows.append(f"| {name} | {m} | {c.get('stage')} | {c.get('load_s')} | {st[0] if st else None} | {steady} | {st} | {f('selfcheck')} | {f('step1')} | "
                        f"{c.get('lora_sha')} | {[round(x, 5) for x in (c.get('losses') or [])][:6]} | {(c.get('error') or '')[:160]} |")
    env = next((c for n in ("base", "head") for c in _cells(obs.get(n)).values() if c.get("torch")), {})
    rows += ["", f"torch {env.get('torch')} hip {env.get('hip')} triton {env.get('triton')} device {env.get('device')}"]
    return "\n".join(rows)
