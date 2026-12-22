#!/usr/bin/env python3
"""Criteria: real GPU training writes TensorBoard to the chosen folder, with the same losses as the base."""

from __future__ import annotations

TITLE = "Studio SFT / DPO on the GPU with TensorBoard on, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
RUNS = ("warmup", "sft", "sft_no_folder", "sft_no_folder_2", "dpo")


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _runs(o):
    return (o or {}).get("runs") or {}


def _trained(o, name):
    r = _runs(o).get(name) or {}
    return bool(r.get("completed")) and len(r.get("losses") or []) >= 12


def gates(obs):
    s = _states(obs)
    out = [("GPU visible in every state", all(v.get("gpu") and v.get("hip") for v in s.values()),
            str({n: v.get("gpu") for n, v in s.items()}))]
    out.append(("every state set up", not any(v.get("setup_error") for v in s.values()),
                "; ".join(f"{n}: {v['setup_error']}" for n, v in s.items() if v.get("setup_error"))))
    for name in RUNS:
        bad = {n: {k: (_runs(v).get(name) or {}).get(k) for k in ("error", "exception", "status")}
               for n, v in s.items() if not _trained(v, name)}
        out.append((f"{name} trained in every state", not bad, str(bad)[:600]))
    b, h = s.get("base") or {}, s.get("head") or {}
    for name in RUNS:
        lb, lh = ((_runs(x).get(name) or {}).get("losses") or [] for x in (b, h))
        ok = bool(lb) and len(lb) == len(lh) and max(abs(x - y) for x, y in zip(lb, lh)) <= 0.05
        out.append((f"{name} losses match base", ok, f"base {lb} head {lh}"))
    return out


def table(obs):
    rows = ["| state | run | events in | s | peak GiB | first / last loss |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for name, r in _runs(v).items():
            loss = r.get("losses") or [None]
            rows.append(f"| {n} | {name} | {r.get('event_dirs')} | {r.get('train_runtime')} | "
                        f"{r.get('peak_gib')} | {loss[0]} / {loss[-1]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    r = _runs(base)
    return bool(r) and not (r.get("sft") or {}).get("in_chosen") and not (r.get("dpo") or {}).get("in_chosen")


def head_is_fixed(head):
    r = _runs(head)
    return all((r.get(n) or {}).get("in_chosen") for n in ("sft", "dpo")) and bool(
        (r.get("sft_no_folder") or {}).get("own_subfolders"))
