#!/usr/bin/env python3
"""Criteria for probes/r6_probe.py (diagnostic): Auto Qwen-Image-2.1-Turbo on gfx1151, base (dense shards + W8A8
build at load) vs head (hosted INT8-ConvRot DiT read as native W8A8), cold and warm cache, plus the head kill switch.
Gates prove each arm ran what it claims; the table carries load seconds, download bytes, s/image and LPIPS."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: Auto Qwen-Image-2.1-Turbo reads the hosted INT8-ConvRot DiT (cold / warm load, pixels)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia", "multi_gpu"]
HOSTED = ("Hc", "Hw")
DENSE = ("Bc", "Bw", "Hk")


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _hosted(rec: dict) -> int:
    return int((rec.get("marks") or {}).get("hosted_auto_pick") or 0)


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    arms = _arms(head)
    want = len(head.get("sides") or [])
    n = int(head.get("prompts") or 3)
    bad = [t for t, r in arms.items() if r.get("verdict") != "ok" or len(r.get("renders") or []) < n]
    miss = [t for t, r in arms.items() if r.get("side") in HOSTED and _hosted(r) <= 0]
    leak = [t for t, r in arms.items() if r.get("side") in DENSE and _hosted(r) > 0]
    return [
        ("base pytest collected", bool((base.get("pytest") or {}).get("cases")), str((base.get("pytest") or {}).get("rc"))),
        ("head pytest collected", bool((head.get("pytest") or {}).get("cases")), str((head.get("pytest") or {}).get("rc"))),
        ("every arm loaded and rendered", len(arms) == want and not bad, f"{len(arms)} of {want} arms, failed {bad}"),
        ("head arms read the hosted file (AUTO pick logged)", not miss, f"missing: {miss}"),
        ("base and kill-switch arms never read it", not leak, f"leaked: {leak}"),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    hp = head.get("pytest") or {}
    failed = sorted(k for k, v in (hp.get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    return False, "diagnostic: see the table"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = [f"torch {head.get('torch')} hip {head.get('hip')} arch {head.get('arch')} platform {head.get('platform')} "
         f"disk free {head.get('disk_free_gib')} GiB", "",
         "| arm | tree | cache | load s | cache grew GiB | hosted pick lines | s/image (renders 2..n) | first render s | "
         "peak alloc GiB |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, rec in sorted(_arms(head).items(), key = lambda kv: list("BcHcBwHwHk").index(kv[1].get("side", "Bc")[0])):
        walls = [r.get("wall_s") for r in rec.get("renders") or [] if r.get("wall_s")]
        allocs = [r.get("alloc_gib") for r in rec.get("renders") or [] if r.get("alloc_gib")]
        L.append(f"| {rec.get('side')} | {rec.get('tree')} | {rec.get('cache')} | {rec.get('load_s')} | "
                 f"{round((rec.get('cache_grew_bytes') or 0) / 2**30, 2)} | {_hosted(rec)} | "
                 f"{round(statistics.median(walls[1:]), 3) if len(walls) > 1 else None} | {walls[0] if walls else None} | "
                 f"{max(allocs) if allocs else None} |")
    sc = head.get("scores") or {}
    L += ["", "| pair | identical | LPIPS mean | LPIPS max | PSNR | per-prompt LPIPS |", "|---|---|---|---|---|---|"]
    for p in sc.get("pairs") or []:
        same = bool(p.get("rows")) and all(r.get("identical") for r in p["rows"])
        L.append(f"| {p['a']} vs {p['b']} | {same} | {p.get('lpips_mean')} | {p.get('lpips_max')} | "
                 f"{p.get('psnr_mean')} | {[r.get('lpips') for r in p.get('rows') or []]} |")
    return "\n".join(L)
