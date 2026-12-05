#!/usr/bin/env python3
"""Criteria for probes/gdn_fp32_probe.py (zoo#3331): float32 gated delta through transformers 5.26's kernels
hub Func recursed at the base and runs the torch reference at the head; bfloat16 keeps fla at both."""

from __future__ import annotations

TITLE = "float32 gated delta behind the kernels hub Func on gfx11, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
MODELS = ("qwen3_5", "qwen3_next")
TOL = 2e-3


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: env built", o.get("env") in ("built", "reused"), str(o.get("env"))))
        out.append((f"{name}: ROCm torch on gfx11", bool(o.get("hip")) and str(o.get("arch") or "").startswith("gfx11"),
                    f"torch {o.get('torch')} hip {o.get('hip')} arch {o.get('arch')}"))
        out.append((f"{name}: transformers 5.26.0", o.get("transformers") == "5.26.0", str(o.get("transformers"))))
        out.append((f"{name}: no setup error", not o.get("setup_error"), str(o.get("setup_error"))[:200]))
        cases = o.get("cases") or {}
        types = {c.get("ref_type") for c in cases.values()}
        out.append((f"{name}: reference is the kernels hub Func", types == {"Func"}, str(sorted(map(str, types)))))
        out.append((f"{name}: every case ran", len(cases) == 2 * len(MODELS), f"{len(cases)} cases"))
        for m in MODELS:
            c = cases.get(f"{m}:bfloat16") or {}
            out.append((f"{name}: {m} bfloat16 control runs on fla", bool(c.get("ok")) and c.get("finite")
                        and c.get("torch_path_calls") == 0, str({k: c.get(k) for k in ("ok", "error_type", "torch_path_calls")})))
    return out


def table(obs: dict) -> str:
    states = _states(obs)
    names = list(states)
    rows = ["| case | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    keys = []
    for o in states.values():
        keys += [k for k in (o.get("cases") or {}) if k not in keys]
    for k in keys:
        cells = []
        for o in states.values():
            c = (o.get("cases") or {}).get(k) or {}
            if c.get("ok"):
                cells.append(f"ok, max err {c.get('max_abs_err'):.2e}, torch-path calls {c.get('torch_path_calls')}, {c.get('seconds')} s")
            else:
                cells.append(f"{c.get('error_type')}: {str(c.get('error'))[:80]}")
        rows.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def base_shows_defect(base: dict):
    errs = [(base.get("cases") or {}).get(f"{m}:float32", {}).get("error_type") for m in MODELS]
    return all(e == "RecursionError" for e in errs), f"float32 errors {errs}"


def head_is_fixed(head: dict):
    bad = []
    for m in MODELS:
        c = (head.get("cases") or {}).get(f"{m}:float32") or {}
        if not (c.get("ok") and c.get("finite") and (c.get("max_abs_err") or 1) < TOL and (c.get("torch_path_calls") or 0) > 0):
            bad.append(f"{m}: {c}")
    return not bad, "; ".join(bad)[:400]


def state_is_fixed(name: str, obs: dict):
    return head_is_fixed(obs)
