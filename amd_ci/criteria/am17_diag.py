#!/usr/bin/env python3
"""Criteria (diagnostic): step time of one Qwen3-1.7B LoRA cell per launch arm (direct vs Studio-style parent,
one factor changed per arm). Base and head are the A/A pair (or base vs a candidate fix). Informational."""
from __future__ import annotations
import statistics

TITLE = "AM17 gfx1151: training worker launch overhead bisect (direct vs parent-spawned), A/A"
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
            out.append((f"{name}/{m} trained with the state's unsloth", c.get("stage") == "done" and f.startswith(str(o.get("checkout"))),
                        f or str(c.get("error") or c.get("stderr_tail"))[-300:]))
    return out


def base_shows_defect(base):
    return False


def head_is_fixed(head):
    return True


def state_is_fixed(name, obs):
    return True


def head_is_worse(base, head):
    return False, "diagnostic"


def _mean(c):
    s = c.get("step_s") or []
    n = len(s) - 3  # profiler window excluded
    s = s[3:n] if n > 6 else s[3:]
    return round(statistics.mean(s), 4) if s else None


def table(obs):
    rows = ["| arm | base s/step | head s/step | head/base | base/direct | head/direct | base GPU busy/wall | head GPU busy/wall | weights base==head | worker AMD_SERIALIZE_COPY base/head |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    keys = []
    for name in ("base", "head"):
        for m in _cells(obs.get(name)):
            if m not in keys:
                keys.append(m)
    ref = {n: _mean(_cells(obs.get(n)).get("direct") or {}) for n in ("base", "head")}
    errs = []
    for k in keys:
        v, b, sh, ev = {}, {}, {}, {}
        for name in ("base", "head"):
            c = _cells(obs.get(name)).get(k) or {}
            v[name] = _mean(c)
            sh[name] = c.get("lora_sha")
            ev[name] = ((c.get("diag") or {}).get("env") or {}).get("AMD_SERIALIZE_COPY")
            pr = c.get("prof") or {}
            b[name] = f"{pr.get('device_busy_s_per_step')}/{pr.get('wall_s_per_step')}" if pr else None
            if c.get("error"):
                errs.append(f"- {name}/{k}: {c.get('error')[:400]}")
        r = lambda x, y: round(x / y, 4) if x and y else None
        rows.append(f"| {k} | {v['base']} | {v['head']} | {r(v['head'], v['base'])} | {r(v['base'], ref['base'])} | "
                    f"{r(v['head'], ref['head'])} | {b['base']} | {b['head']} | {sh['base'] == sh['head'] and sh['base'] is not None} | {ev['base']}/{ev['head']} |")
    return "\n".join(rows + ["", "mean step seconds over steps 4..N-3 (last 3 = profiler window)."] + errs)
