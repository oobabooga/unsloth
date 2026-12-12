#!/usr/bin/env python3
"""Criteria (diagnostic): Windows gfx1151 rocBLAS vs hipBLASLt step time per training config.
Code-identical states; base vs head of one backend is the A/A pair. Informational: green once every arm reported."""
from __future__ import annotations
import statistics

TITLE = "AM16 gfx1151 Windows: rocBLAS vs hipBLASLt per config (model x LoRA/QLoRA/full x seq), A/A"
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
            want = "Cublaslt" if "_lt#" in m else "Cublas"
            out.append((f"{name}/{m} BLAS backend {want}", str(c.get("blas_lib", "")).endswith(want), str(c.get("blas_lib"))))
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
    s = (c.get("step_s") or [])[3:]
    return round(statistics.mean(s), 4) if s else None


def table(obs):
    rows = ["| cell | base rb | head rb | base lt | head lt | lt/rb (base) | lt/rb (head) | A/A rb | A/A lt | loss rb | loss lt |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = []
    for name in ("base", "head"):
        for m in _cells(obs.get(name)):
            k = m.rsplit("_", 1)[0]
            if k not in keys:
                keys.append(k)
    errs = []
    for k in keys:
        v = {}
        for name in ("base", "head"):
            cs = _cells(obs.get(name))
            for be in ("rb", "lt"):
                c = cs.get(f"{k}_{be}#0") or {}
                v[(name, be)] = _mean(c)
                v[(name, be, "loss")] = [round(x, 3) for x in (c.get("losses") or [])][-3:]
                if c.get("error"):
                    errs.append(f"- {name}/{k}_{be}: {c.get('error')[:400]}")
        def r(x, y):
            return round(x / y, 4) if x and y else None
        rows.append(f"| {k} | {v[('base','rb')]} | {v[('head','rb')]} | {v[('base','lt')]} | {v[('head','lt')]} | "
                    f"{r(v[('base','lt')], v[('base','rb')])} | {r(v[('head','lt')], v[('head','rb')])} | "
                    f"{r(v[('head','rb')], v[('base','rb')])} | {r(v[('head','lt')], v[('base','lt')])} | "
                    f"{v[('base','rb','loss')]} | {v[('base','lt','loss')]} |")
    env = next((c for n in ("base", "head") for c in _cells(obs.get(n)).values() if c.get("torch")), {})
    rows += ["", "mean step seconds over steps 4..N; lt/rb < 1 means hipBLASLt is faster.",
             f"torch {env.get('torch')} hip {env.get('hip')} device {env.get('device')} {env.get('arch')} tf {env.get('transformers')} "
             f"trl {env.get('trl')} bnb {env.get('bitsandbytes')}"]
    return "\n".join(rows + ([""] + errs if errs else []))
