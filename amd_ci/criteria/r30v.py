#!/usr/bin/env python3
"""Criteria for probes/r30v_probe.py: a crash is a result, not a fault of the kit."""
TITLE = "How much shared memory a Vulkan program may use on an integrated Radeon under Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    h = obs.get("head") or {}; return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("at least one engine drew", any("sha" in x for r in h.get("rounds") or [] for x in r["pictures"]), "")]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or head.get("stopped") or "measured")[-600:]
def table(obs):
    h = obs.get("head") or {}; o = [f"start {h.get('start')}, stopped: {h.get('stopped')}", "", "| engines | GPU memory of all, MiB | free RAM | seconds | pictures | alive |", "|---|---|---|---|---|---|"]
    for r in h.get("rounds") or []: o.append(f"| {r['engines']} | {r.get('adapter_max')} | {(r.get('mem') or [''])[0]} | {[x.get('s') for x in r['pictures']]} | {sorted({x.get('sha') or x.get('error', '')[:80] + ' ' + str(x.get('rc')) for x in r['pictures']})} | {r.get('alive')} |")
    return "\n".join(o)
