#!/usr/bin/env python3
"""Criteria for probes/r38j_probe.py: an edit without a size keeps the shape of the photo; before it came back square."""
TITLE = "Edit over MCP without a size, FLUX.2 klein 4B, gfx1151"
MODE = "differential"
NEEDS = []
E = ("reference", "no_workflow")
def _a(o): return (o or {}).get("answers") or {}
def _s(o, k): return (_a(o).get(k) or {}).get("size")
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("each side ran its own tree", bool(b.get("own_tree") and h.get("own_tree")), str((b.get("error"), h.get("error")))[-500:]),
            ("the photo is 832x1248 and the same on both", _s(b, "photo") == [832, 1248] and (_a(b).get("photo") or {}).get("sha") == (_a(h).get("photo") or {}).get("sha"), ""),
            ("a given size stays, same picture on both", _s(b, "sized") == [768, 768] and (_a(b).get("sized") or {}).get("sha") == (_a(h).get("sized") or {}).get("sha"), str((_a(b).get("sized"), _a(h).get("sized")))[:300])]
def base_shows_defect(o):
    ok = all(_s(o, k) == [1024, 1024] for k in E); return ok, str({k: _s(o, k) for k in E})
def head_is_fixed(o):
    s = [_a(o).get(k) or {} for k in E]; ok = all(x.get("size") and x["size"] == x.get("named") and abs(x["size"][0] / x["size"][1] - 832 / 1248) < 0.02 for x in s); return ok, str({k: _s(o, k) for k in E})
def table(obs):
    k = ("size", "named", "s", "sha", "refused")
    return "\n".join(["| state | request | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:200].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in _a(obs.get(s)).items()])
