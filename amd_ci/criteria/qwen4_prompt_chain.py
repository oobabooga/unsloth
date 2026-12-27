# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Worse = head crashes or answers one of the prompts with other text than base."""
import re

TITLE = "Qwen4 UD-Q4_K_XL: prompt chain on ROCm, the planned environment of each state"
MODE = "regression"
NEEDS = ["discrete_gpu"]


def _states(o):
    return {n: v for n, v in o.items() if not n.startswith("_")}


def _engaged(v):
    return any(float(m) > 0 for l in v.get("chain") or [] for m in re.findall(r"products ([\d.]+) MiB", l))


def gates(obs):
    s = _states(obs)
    return [
        ("every state answered all 6 prompts", all(len(v.get("cases") or []) == 6 for v in s.values()),
         ", ".join(f"{n}={len(v.get('cases') or [])} {v.get('error')}" for n, v in s.items())),
        ("experts in ROCm_Host, the rest on ROCm", all(any("ROCm_Host" in l for l in v.get("buffers") or []) for v in s.values()), ""),
        ("the chain uploads at head and not at base", _engaged(s.get("head") or {}) and not _engaged(s.get("base") or {}),
         ", ".join(f"{n}={_engaged(v)}" for n, v in s.items())),
    ]


def _texts(v):
    return [c["text"] for c in v.get("cases") or []]


def table(obs):
    out = ["| state | engaged | prompt ms | writing tok/s | chain |", "|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        c = v.get("cases") or []
        out.append(f"| {n} | {_engaged(v)} | {[round(x['prompt_ms']) for x in c]} | {[round(x['tg'], 1) for x in c]} | {(v.get('chain') or ['-'])[-1][:200]} |")
    return "\n".join(out)


def head_is_worse(base, head):
    b, h = _texts(base), _texts(head)
    same = sum(x == y for x, y in zip(b, h))
    lp = max((abs(p - q) for x, y in zip(base["cases"], head["cases"]) for p, q in zip(x["logprobs"], y["logprobs"]) if p is not None and q is not None), default = None)
    return len(h) < len(b) or same < len(b), f"{same} of {len(b)} replies equal, largest log probability difference {lp}, exit {base.get('exit_code')} / {head.get('exit_code')}"
