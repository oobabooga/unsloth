#!/usr/bin/env python3
"""Criteria for probes/h3i_shared_upload_probe.py: base turns private checkpoint pages anonymous on ROCm uploads,
head keeps them clean (shared views) and renders the same pixels."""

from __future__ import annotations

TITLE = "MiniMax-H3-Image ROCm upload: anonymous pages in private checkpoint mappings, base versus head"
MODE = "differential"
NEEDS = ["gpu"]
CASES = ("resident", "dit_resident")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _anon(case):
    return max((case.get(k) or {}).get("private_anon_kb", 0) or 0 for k in ("after_load", "after_render"))


def gates(obs):
    out = []
    states = _states(obs)
    for name, o in states.items():
        cases = o.get("cases") or {}
        out.append((f"{name}: both placements observed", all(c in cases for c in CASES), str(list(cases))))
        for cname, c in cases.items():
            out.append((f"{name}/{cname}: ran", c.get("rc") == 0, c.get("tail", "")[-400:] if c.get("rc") else "ok"))
            out.append((
                f"{name}/{cname}: ROCm torch, GPU visible",
                bool(c.get("torch_hip")) and bool(c.get("cuda_available")),
                f"hip={c.get('torch_hip')} wanted={c.get('shared_mapping_wanted')}",
            ))
            before = c.get("before_load") or {}
            out.append((
                f"{name}/{cname}: weights start in clean private file mappings",
                before.get("private_maps", 0) >= 2 and before.get("private_anon_kb", 1) == 0,
                str(before),
            ))
        ctl = [((c.get("control") or {}).get("private_anon_kb", 0) or 0) for c in cases.values()]
        out.append((f"{name}: positive control (plain private-mapped 1 GiB H2D copy) turns pages anonymous",
                    bool(ctl) and min(ctl) > 512 * 1024, f"anon kB {ctl}"))
    if "base" in states and "head" in states:
        for cname in CASES:
            b = ((states["base"].get("cases") or {}).get(cname) or {}).get("images") or []
            h = ((states["head"].get("cases") or {}).get(cname) or {}).get("images") or []
            diff = max((abs(x - y) for bi, hi in zip(b, h) for x, y in zip(bi, hi)), default = None)
            out.append((
                f"{cname}: head renders match base",
                bool(b) and len(b) == len(h) and diff is not None and diff <= 1e-3,
                f"max abs diff {diff}",
            ))
    return out


def base_shows_defect(base):
    hits = {n: _anon(c) for n, c in (base.get("cases") or {}).items()}
    return any(v > 0 for v in hits.values()), f"private-mapping anonymous kB: {hits}"


def head_is_fixed(head):
    cases = head.get("cases") or {}
    anon = {n: _anon(c) for n, c in cases.items()}
    shared = {n: (c.get("after_load") or {}).get("shared_maps", 0) for n, c in cases.items()}
    ok = bool(cases) and all(v == 0 for v in anon.values()) and all(v > 0 for v in shared.values())
    return ok, f"anon kB {anon}, shared maps {shared}"


def table(obs):
    rows = [
        "| state | case | placement | anon kB after load | anon kB after render | shared maps | shared Rss kB |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, o in _states(obs).items():
        for cname, c in (o.get("cases") or {}).items():
            al, ar = c.get("after_load") or {}, c.get("after_render") or {}
            rows.append(
                f"| {name} | {cname} | {c.get('placement')} | {al.get('private_anon_kb')} | "
                f"{ar.get('private_anon_kb')} | {al.get('shared_maps')} | {ar.get('shared_rss_kb')} |"
            )
    return "\n".join(rows)
