#!/usr/bin/env python3
"""Criteria for probes/r29h_probe.py: every cell ran; a crash is a result, not a fault of the kit."""
TITLE = "Picture sizes that change in one engine process: ROCm build against Vulkan build, Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    h = obs.get("head") or {}; c = _c(obs); want = len(((h.get("args") or {}).get("cells") or "").split(","))
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("HIP SDK found", bool(h.get("sdk")), str(h.get("sdk"))), ("every cell drew a picture", len(c) == want and all(any("sha" in x for x in r["pictures"]) for r in c), str([(r["cell"], len(r["pictures"]), len(r["crashes"])) for r in c]))]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| cell | pictures | crashes (size before > size, exit code) | median s by size | different pictures per size | cut |", "|---|---|---|---|---|---|"]
    for r in _c(obs):
        t, h = {}, {}
        for x in r["pictures"]:
            if "sha" in x: t.setdefault(x["size"], []).append(x["s"]); h.setdefault(x["size"], set()).add(x["sha"])
        o.append(f"| {r['cell']} | {sum(len(v) for v in t.values())} | {[(x['before'], x['size'], x['rc'], x['since_start']) for x in r['crashes']]} | { {k: sorted(v)[len(v) // 2] for k, v in t.items()} } | { {k: len(v) for k, v in h.items()} } | {r.get('cut')} |")
    return "\n".join(o)
