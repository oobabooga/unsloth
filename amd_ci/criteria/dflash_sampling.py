#!/usr/bin/env python3
"""Criteria: sampled DFlash2 drafts must not slow Muse Glimmer down on AMD. Pairs with probes/dflash_sampling_probe.py."""
from __future__ import annotations

TITLE = "Muse Glimmer DFlash2 on gfx1151: greedy drafts (base) versus sampled drafts (head)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu", "exclusive_gpu", "linux", "windows"]
BUFFER = {"rocm-gfx1151": "ROCm0", "vulkan": "Vulkan0"}


def _ran(state_obs, asset):
    b = ((state_obs or {}).get("backends") or {}).get(asset) or {}
    rounds = b.get("rounds") or []
    ok = not b.get("error") and rounds and all(BUFFER[asset] in " ".join(r["buffers"]) and "draft-dflash" in r["drafters"] and not r["aborts"]
                                               for r in rounds)
    return bool(ok), b.get("error") or f"{len(rounds)} rounds, buffers {[r['buffers'] for r in rounds][:1]}"


def gates(obs):
    out = []
    for state, change in (("base", False), ("head", True)):
        out.append((f"{state} tree is the right one", (obs.get(state) or {}).get("tree_has_change") is change, ""))
        ok, why = _ran(obs.get(state), "rocm-gfx1151")
        out.append((f"{state} ran DFlash2 on the ROCm GPU", ok, why))
    return out


def _mean(state, asset, key):
    r = state["backends"][asset]["rounds"]
    return sum(x[key] for x in r) / len(r)


def table(obs):
    rows = ["| backend | state | tok/s per round | tokens per check | tool calls ok | same seed same text | checkpoint restores |", "|---|---|---|---|---|---|---|"]
    for asset in BUFFER:
        zero = []
        for s in ("base", "head"):
            b = ((obs.get(s) or {}).get("backends") or {}).get(asset) or {}
            r = b.get("rounds") or []
            zero.append(b.get("t0") or [])
            rows.append(f"| {asset} | {s} | {[x['tok_s'] for x in r] or b.get('error', 'not run')} | {[x['per_check'] for x in r]} | "
                        f"{[x['tools_ok'] for x in r]} | {[x['same_seed_same_text'] for x in r][:1]} | {[x['restores'] for x in r]} |")
        rows.append(f"| {asset} | T=0 text, base and head | {sum(x == y for x, y in zip(*zero))}/{len(zero[0])} equal | | | | |")
    return "\n".join(rows)


def head_is_worse(base, head):
    worse, notes = False, []
    for asset in BUFFER:
        if not all(_ran(s, asset)[0] for s in (base, head)):
            notes.append(f"{asset}: not measured")
            continue
        d = _mean(head, asset, "tok_s") / _mean(base, asset, "tok_s") - 1
        notes.append(f"{asset}: {100 * d:+.1f}% tok/s")
        worse |= d < -0.03
    return worse, "; ".join(notes)
