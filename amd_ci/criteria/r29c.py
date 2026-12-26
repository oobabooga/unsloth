#!/usr/bin/env python3
"""Criteria for probes/r29c_probe.py: six arms ran and the switches took effect."""
TITLE = "Vulkan matmul per GGUF weight type, with and without cooperative matrix and integer dot product, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _a(obs): return (obs.get("head") or {}).get("arms") or []
def gates(obs):
    h = obs.get("head") or {}; a = _a(obs); dev = {x["arm"]: " ".join(x["device"]) for x in a}
    ok = all("matrix cores: none" in dev.get(n, "") for n in dev if n.startswith("no_coopmat")) and all("int dot: 0" in dev.get(n, "") for n in dev if "intdot" in n) and "matrix cores: none" not in dev.get("as_is", "matrix cores: none")
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("six arms, all types", len(a) == 6 and all(x["rc"] == 0 and x["block_ms"] and len(x["block_ms"]) == 7 for x in a), str([(x["arm"], x["rc"]) for x in a])), ("switches took effect", ok, str(dev)[:900])]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    a = _a(obs); t = list((a[0].get("block_ms") or {}) if a else {})
    return "\n".join(["| arm | " + " | ".join(t) + " |", "|---" * (len(t) + 1) + "|"] + [f"| {x['arm']} | " + " | ".join(str((x.get("block_ms") or {}).get(k)) for k in t) + " |" for x in a])
