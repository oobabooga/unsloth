#!/usr/bin/env python3
"""Criteria for probes/rotq_e2e_probe.py: int8 W8A8 render, shipped rotq kernel vs the fast one, gfx1151. Gates: every
arm rendered, each arm ran the kernel it names (engagement), and every image is pixel identical to origin/main's for
the same seed. The table carries steady ms/step and s/image per arm (ABBA order) and the medians."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: int8 W8A8 e2e, shipped vs fast rotq kernel (ABBA, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]


def _arms(obs: dict, state: str) -> list:
    return (obs.get(state) or {}).get("arms") or []


def _timed(arm: dict) -> list:
    return [g for g in arm.get("gens") or [] if g["gen"] >= 2]


def _engaged(arm: dict) -> bool:
    c = arm.get("launch_counts") or {}
    if arm["arm"] == "new":
        return c.get("_launch_rotq_fast", 0) > 0 and c.get("_launch_rotq", 0) == 0
    return c.get("_launch_rotq", 0) > 0 and c.get("_launch_rotq_fast", 0) == 0


def _pix(obs: dict) -> tuple:
    ref: dict = {}
    for a in _arms(obs, "base"):
        for g in a.get("gens") or []:
            ref.setdefault(g["gen"], set()).add(g.get("pix_sha"))
    bad = []
    n = 0
    for a in _arms(obs, "head"):
        for g in a.get("gens") or []:
            n += 1
            if ref.get(g["gen"]) != {g.get("pix_sha")}:
                bad.append(f"arm{a['i']}:{a['arm']} gen{g['gen']}")
    return n, bad, all(len(v) == 1 for v in ref.values()) and bool(ref)


def gates(obs: dict) -> list:
    base, head = _arms(obs, "base"), _arms(obs, "head")
    ok = [a for a in base + head if a.get("verdict") == "ok"]
    n, bad, base_stable = _pix(obs)
    oracle = (obs.get("head") or {}).get("oracle")
    extra = [] if oracle is None else [("kernel oracle (head): every case passed", all(o.get("rc") == 0 for o in oracle),
                                        str([(o["tag"], o.get("rc"), o.get("s")) for o in oracle]))]
    return extra + [("every arm rendered", bool(base) and bool(head) and len(ok) == len(base) + len(head),
             str([(a.get("arm"), a.get("verdict"), str(a.get("error"))[:200]) for a in base + head])[:600]),
            ("engagement: each arm ran the kernel it names", all(_engaged(a) for a in head) and bool(head),
             str([(a["arm"], a.get("launch_counts")) for a in head])[:600]),
            ("pixels identical to origin/main, every head image", n > 0 and not bad and base_stable,
             f"{n} images compared, mismatches {bad[:8]}, base repeat-stable {base_stable}")]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only"


def _med(vals: list):
    return round(st.median(vals), 2) if vals else None


def table(obs: dict) -> str:
    L = ["| state | # | arm | triton | load s | s/image (timed gens) | steady ms/step (timed gens) | rotq launches |",
         "|---|---|---|---|---|---|---|---|"]
    per: dict = {}
    for state in ("base", "head"):
        for a in _arms(obs, state):
            tg = _timed(a)
            key = f"{state}:{a['arm']}"
            per.setdefault(key, {"step": [], "img": []})
            per[key]["step"] += [g["steady_ms_from2"] for g in tg if g.get("steady_ms_from2")]
            per[key]["img"] += [g["s_per_image"] for g in tg]
            L.append(f"| {state} | {a['i']} | {a['arm']} | {a.get('triton')} | {a.get('load_s')} | "
                     f"{[g['s_per_image'] for g in tg]} | {[g.get('steady_ms_from2') for g in tg]} | "
                     f"{a.get('launch_counts')} |")
    L += ["", "| arm | n | median steady ms/step | min..max | median s/image |", "|---|---|---|---|---|"]
    for key, v in per.items():
        L.append(f"| {key} | {len(v['step'])} | {_med(v['step'])} | "
                 f"{min(v['step'], default = None)}..{max(v['step'], default = None)} | {_med(v['img'])} |")
    for o in (obs.get("head") or {}).get("oracle") or []:
        L += ["", f"oracle {o['tag']}: rc {o.get('rc')} in {o.get('s')} s", "```"] + (o.get("log_tail") or [])[-25:] + ["```"]
    old, new = per.get("head:old", {}).get("step", []), per.get("head:new", {}).get("step", [])
    if old and new:
        d = (st.median(new) - st.median(old)) / st.median(old) * 100
        L += ["", f"new vs old (same tree, ABBA): {d:+.2f}% ms/step; old spread {max(old) - min(old):.1f} ms, new "
                  f"spread {max(new) - min(new):.1f} ms"]
    return "\n".join(L)
