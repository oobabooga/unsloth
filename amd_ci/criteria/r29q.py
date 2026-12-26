#!/usr/bin/env python3
"""Criteria for probes/r29q_probe.py: every cell ran; a crash is a result, not a fault of the kit."""
TITLE = "Seconds per 1024 px picture: ROCm build against Vulkan build, Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    h = obs.get("head") or {}; c = _c(obs); want = len(((h.get("args") or {}).get("cells") or "").split(","))
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("HIP SDK found", bool(h.get("sdk")), str(h.get("sdk"))), ("every cell drew a picture", len(c) == want and all(any("sha" in x for x in r["pictures"]) for r in c), str([(r["cell"], len(r["pictures"]), len(r["crashes"])) for r in c]))]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def _med(v): v = sorted(v); n = len(v); return (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if v else None
def table(obs):
    o = ["| cell | warm-up s | s after it | median | crashes |", "|---|---|---|---|---|"]; t = {}
    for r in _c(obs):
        v = [x["s"] for x in r["pictures"] if "sha" in x]; k = r["cell"].split("-", 1)[1]; t.setdefault(k, []).append(v[1:]); o.append(f"| {r['cell']} | {v[:1]} | {v[1:]} | {_med(v[1:])} | {[(x['size'], x['rc']) for x in r['crashes']]} |")
    for q in ("klein", "z"):
        a, b = t.get("rocm-" + q) or [], t.get("vulkan-" + q) or []
        if a and b: ra, vb = _med(sum(a, [])), _med(sum(b, [])); o.append(f"\n{q}: ROCm {ra}, Vulkan {vb}, ROCm / Vulkan {ra / vb if vb else 0:.3f}; own / own ROCm {[_med(x) for x in a]}, Vulkan {[_med(x) for x in b]}")
    return "\n".join(o)
