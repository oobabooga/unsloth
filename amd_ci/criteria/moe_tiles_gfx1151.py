#!/usr/bin/env python3
"""Criteria for probes/moe_tiles_probe.py (PR 21926).

Defect: on Triton >= 3.8 the pretuned 4-stage forward tile raises OutOfResources on gfx1151, and at
N = K = 2880 with 32 rows per expert the dX / dW shortlists keep only tiles that fail to compile.
Base shows the defect when any of those fails; head is fixed when every forward shape and both
backward kernels run and match fp32 in both envs, and the Triton 3.6 env keeps the measured tiles.
"""
from __future__ import annotations

TITLE = "gfx1151 MoE pretuned tiles (Triton 3.6 and 3.8) and 2880-dim shortlist"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _env_ok(e: dict) -> bool:
    return bool(e.get("hip")) and e.get("gpu_available") and "gfx1151" in str(e.get("arch"))


def _failures(e: dict) -> list[str]:
    out = []
    for k, r in (e.get("fwd") or {}).items():
        if not r.get("ok"):
            out.append(f"fwd {k}: {r.get('error') or r.get('rel_err')}")
    for k, r in (e.get("backward_2880") or {}).items():
        if not r.get("ok"):
            out.append(f"{k} 2880: {r.get('error') or r.get('rel_err')}")
    return out


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, v in obs.items():
        if name.startswith("_"):
            continue
        for env in ("job", "pt214"):
            e = (v.get("envs") or {}).get(env) or {}
            out.append((f"{name}/{env}: ROCm torch on gfx1151", bool(_env_ok(e)),
                        f"torch {e.get('torch')} triton {e.get('triton')} arch {e.get('arch')} {e.get('inner_error', '')}"))
            out.append((f"{name}/{env}: probe measured 8 forward shapes", len(e.get("fwd") or {}) == 8,
                        str(e.get("inner_stderr_tail", ""))[-300:]))
        tv = ((v.get("envs") or {}).get("pt214") or {}).get("triton", "")
        out.append((f"{name}: torch 2.14 env runs Triton >= 3.8", str(tv).startswith(("3.8", "3.9")), str(tv)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | env | triton | fwd shapes ok | fwd tiles (M,N,K,w,s) / LDS | dX 2880 | dW 2880 |", "|---|---|---|---|---|---|---|"]
    for name, v in obs.items():
        if name.startswith("_"):
            continue
        for env, e in (v.get("envs") or {}).items():
            f = e.get("fwd") or {}
            ok = sum(1 for r in f.values() if r.get("ok"))
            tiles = "; ".join(f"{k}:{r.get('tile')}/{r.get('lds', r.get('error', ''))}" for k, r in f.items())
            b = e.get("backward_2880") or {}
            bw = [str(b.get(k, {}).get("best") or b.get(k, {}).get("error")) + f" err={b.get(k, {}).get('rel_err')}" for k in ("dX", "dW")]
            rows.append(f"| {name} | {env} | {e.get('triton')} | {ok}/{len(f)} | {tiles} | {bw[0]} | {bw[1]} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return any(_failures((base.get("envs") or {}).get(env) or {}) for env in ("job", "pt214"))


def head_is_fixed(head: dict) -> bool:
    envs = head.get("envs") or {}
    if any(_failures(envs.get(env) or {}) for env in ("job", "pt214")):
        return False
    job = envs.get("job") or {}
    # Triton < 3.8 keeps the measured pretuned tiles (a 4-stage forward tile somewhere).
    return any((r.get("tile") or [0] * 5)[4] == 4 for r in (job.get("fwd") or {}).values()) or not str(job.get("triton", "")).startswith("3.6")


def state_is_fixed(name: str, obs: dict):
    return head_is_fixed(obs)
