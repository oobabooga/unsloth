#!/usr/bin/env python3
"""Criteria (AM16 end to end): Studio worker spawn env on Windows gfx1151. Base (main) has no rule: every worker
on rocBLAS. Head: Qwen3-1.7B LoRA worker gets TORCH_BLAS_PREFER_HIPBLASLT=1 and runs hipBLASLt; 0.6B LoRA and
1.7B full finetuning stay on rocBLAS. q17_lora_a / _b are the within-state A/A pair."""
from __future__ import annotations
import statistics

TITLE = "AM16 gfx1151 Windows: Studio training worker spawn BLAS env (base main vs head rule)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows"]
POS = ("q17_lora_a", "q17_lora_b")
NEG = ("q06_lora", "q17_ff")


def _c(o):
    return (o or {}).get("cells") or {}


def _bl(c):
    return str(c.get("blas_lib", "")).rsplit(".", 1)[-1]


def _mean(c):
    s = (c.get("step_s") or [])[3:]
    return statistics.mean(s) if s else None


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _c(o)
        out.append((f"{name} ran every arm", set(cs) >= set(POS + NEG), str(sorted(cs))))
        for m, c in cs.items():
            out.append((f"{name}/{m} trained", c.get("stage") == "done" and bool(c.get("step_s")), str(c.get("error"))[:300]))
            f = str(c.get("unsloth_file") or "")
            out.append((f"{name}/{m} imported the state's unsloth", f.startswith(str(o.get("checkout"))), f))
            if "direct" in m:
                continue
            p = c.get("parent") or {}
            mf = p.get("module_file")
            out.append((f"{name}/{m} parent rule module from the state's tree (or absent at base)",
                        (mf is None) if name == "base" else str(mf).startswith(str(o.get("checkout"))), str(mf)))
            out.append((f"{name}/{m} parent ran ROCm torch", bool(p.get("parent_hip")), str(p.get("parent_hip"))))
    return out


def base_shows_defect(base):
    cs = _c(base)
    return all(_bl(cs.get(m, {})) == "Cublas" for m in POS)


def state_is_fixed(name, obs):
    cs = _c(obs)
    return (all(_bl(cs.get(m, {})) == "Cublaslt" and (cs[m].get("parent") or {}).get("worker_env") == {"TORCH_BLAS_PREFER_HIPBLASLT": "1"} for m in POS)
            and all(_bl(cs.get(m, {})) == "Cublas" and (cs[m].get("parent") or {}).get("worker_env") == {} for m in NEG))


def head_is_fixed(head):
    return state_is_fixed("head", head)


def head_is_worse(base, head):
    b, h = _c(base), _c(head)
    bad = []
    for m in POS + NEG:
        x, y = _mean(b.get(m, {})), _mean(h.get(m, {}))
        if x and y and y > x * 1.03:
            bad.append(f"{m} {x:.3f}->{y:.3f}")
    return bool(bad), "; ".join(bad) or "no arm over +3%"


def table(obs):
    rows = ["| arm | base env | base blas | base mean s | head env | head blas | head mean s | head/base | base loss | head loss |", "|---|---|---|---|---|---|---|---|---|---|"]
    b, h = _c(obs.get("base")), _c(obs.get("head"))
    for m in POS + NEG + tuple(k for k in b if "direct" in k):
        x, y = b.get(m, {}), h.get(m, {})
        mx, my = _mean(x), _mean(y)
        rows.append(f"| {m} | {(x.get('parent') or {}).get('worker_env')} | {_bl(x)} | {mx and round(mx, 4)} | {(y.get('parent') or {}).get('worker_env')} | {_bl(y)} | "
                    f"{my and round(my, 4)} | {round(my / mx, 4) if mx and my else None} | {(x.get('losses') or [None])[-1]} | {(y.get('losses') or [None])[-1]} |")
    hp = next(((c.get("parent") or {}) for c in h.values()), {})
    rows += ["", f"head params read by the rule: { {m: (c.get('parent') or {}).get('params') for m, c in h.items()} }",
             f"parent torch {hp.get('parent_torch')} hip {hp.get('parent_hip')}; parent env after spawn {hp.get('parent_env_after')}"]
    return "\n".join(rows)
