#!/usr/bin/env python3
"""Criteria (G753): MoE autotune cold cost on gfx1151 (unsloth_triton is the default MoE backend there).

  base_shows_defect  the base cold first step spends >= 20% of its time in the MoE autotune
  head_is_fixed      the head cold first step spends < 20% of its time in the MoE autotune
  The table adds the cross-state comparison (cold first step ratio, steady-state medians with the base A/A
  spread over its three arms, cold-arm per-step loss differences), judged by the reader.

Gates (non-vacuity): both states ran on ROCm gfx1151 with the unsloth_triton backend, imported their own
checkout's autotuning module; the cold arm ran the MoE autotune; warm arms hit the disk cache (no autotune).
"""
from __future__ import annotations

import statistics

TITLE = "G753: MoE autotune cold first step on gfx1151 (unsloth_triton)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia", "windows"]


def _arm(o, arm):
    return (((o or {}).get("train") or {}).get(arm) or {}).get("res") or {}


def _steady(o):
    return [r["steady_median_s"] for a in ("cold", "warm1", "warm2") if (r := _arm(o, a)).get("steady_median_s")]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        c = _arm(o, "cold")
        out.append((f"{name} cold arm ran", bool(c), str((((o.get("train") or {}).get("cold") or {}).get("tail") or "")[-300:])))
        out.append((f"{name} ROCm gfx1151", str(c.get("arch", "")).startswith("gfx1151") and bool(c.get("hip")),
                    f"{c.get('arch')} hip {c.get('hip')} torch {c.get('torch')} triton {c.get('triton')}"))
        out.append((f"{name} backend unsloth_triton", c.get("moe_backend") == "unsloth_triton", str(c.get("moe_backend"))))
        out.append((f"{name} own autotuning module", str(c.get("autotuning_file", "")).startswith(ck), str(c.get("autotuning_file"))))
        if name == "base":
            out.append((f"{name} cold arm autotuned", (c.get("moe_autotune_calls_first_step") or 0) > 0,
                        f"calls {c.get('moe_autotune_calls_first_step')} benches {c.get('benches_first_step')}"))
        for w in ("warm1", "warm2"):
            r = _arm(o, w)
            out.append((f"{name} {w} hit the cache", bool(r) and r.get("moe_autotune_calls_first_step") == 0,
                        f"calls {r.get('moe_autotune_calls_first_step')}"))
    return out


def table(obs):
    rows = ["| state | arm | first step s | MoE autotune s | configs benched | bench s | JIT s | steady s/step | final loss |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for a in ("cold", "warm1", "warm2"):
            r = _arm(obs.get(name), a)
            if r:
                rows.append(f"| {name} | {a} | {r.get('first_step_s')} | {r.get('moe_autotune_first_step_s')} | "
                            f"{r.get('benches_first_step')} | {r.get('bench_first_step_s')} | {r.get('jit_first_step_s')} | "
                            f"{r.get('steady_median_s')} | {(r.get('losses') or [None])[-1]} |")
    rows += ["", "| state | shape | tune wall s | configs benched | bench s | JIT s |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        sw = (((obs.get(name) or {}).get("sweep") or {}).get("res") or {})
        for s in sw.get("shapes") or []:
            rows.append(f"| {name} | {s.get('name')} | {s.get('wall_s')} | {len(s.get('benches') or [])} | "
                        f"{s.get('bench_s')} | {s.get('jit_s')} | {s.get('error', '') or s.get('skipped', '')}")
    rows += ["", comparison(obs)]
    return "\n".join(rows)


def base_shows_defect(base):
    c = _arm(base, "cold")
    return bool(c.get("first_step_s")) and (c.get("moe_autotune_first_step_s") or 0) >= 0.2 * c["first_step_s"]


def _share(o):
    c = _arm(o, "cold")
    return (c.get("moe_autotune_first_step_s") or 0) / c["first_step_s"] if c.get("first_step_s") else None


def head_is_fixed(head):
    share = _share(head)
    return share is not None and share < 0.2


def comparison(obs):
    base, head = obs.get("base") or {}, obs.get("head") or {}
    bc, hc = _arm(base, "cold"), _arm(head, "cold")
    bs, hs = _steady(base), _steady(head)
    if not (bc.get("first_step_s") and hc.get("first_step_s") and bs and hs):
        return "comparison: incomplete"
    bmed, hmed = statistics.median(bs), statistics.median(hs)
    spread = max(bs) - min(bs)
    bl, hl = bc.get("losses") or [], hc.get("losses") or []
    rel = max((abs(a - b) / abs(a) for a, b in zip(bl, hl)), default=None)
    return (f"cold first step {bc['first_step_s']} -> {hc['first_step_s']} s ({hc['first_step_s'] / bc['first_step_s']:.3f}x); "
            f"autotune share {_share(base):.3f} -> {_share(head):.3f}; steady median {bmed:.4f} -> {hmed:.4f} s "
            f"(base arms {bs}, head arms {hs}, base A/A spread {spread:.4f}); cold-arm max per-step loss rel diff {rel}")
