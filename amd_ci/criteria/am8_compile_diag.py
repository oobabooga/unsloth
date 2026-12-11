#!/usr/bin/env python3
"""Criteria (diagnostic): does compiled Unsloth LoRA SFT work on Windows ROCm gfx1151, and is it faster than eager?

Base and head are the same code (no-op patch): each state ran Dynamo off and on, so off(base) vs off(head) and
on(base) vs on(head) are the A/A pairs. Informational: the run is green once every arm reported."""
from __future__ import annotations
import statistics

TITLE = "Windows ROCm gfx1151: Qwen3-0.6B LoRA SFT, torch.compile on vs TORCHDYNAMO_DISABLE=1 (A/A over two states)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "nvidia"]


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _cells(o)
        out.append((f"{name} ran both arms", set(cs) == {"on", "off"}, str(sorted(cs))))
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


def _med(xs):
    return statistics.median(xs) if xs else None


def table(obs):
    rows = ["| state | arm | stage | dynamo disabled | graphs | breaks | load s | first step s | median s/step (steps 6+) | losses (first, 10th, last) | peak MiB | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for m, c in sorted(_cells(obs.get(name)).items()):
            st = c.get("step_s") or []
            ls = c.get("losses") or []
            pick = ", ".join(f"{ls[i]:.4f}" for i in (0, min(9, len(ls) - 1), len(ls) - 1)) if ls else ""
            med = _med(st[5:])
            rows.append(f"| {name} | {m} | {c.get('stage')} | {c.get('dynamo_disabled')} | {c.get('unique_graphs')} | "
                        f"{c.get('graph_breaks')} | {c.get('load_s')} | {st[0] if st else ''} | "
                        f"{'' if med is None else f'{med:.4f}'} | {pick} | {c.get('peak_alloc_mib')} | "
                        f"{(c.get('error') or '')[:200]} |")
    env = next((c for n in ("base", "head") for c in _cells(obs.get(n)).values() if c.get("torch")), {})
    rows.append("")
    rows.append(f"torch {env.get('torch')} hip {env.get('hip')} triton {env.get('triton')} device {env.get('device')}")
    return "\n".join(rows)
