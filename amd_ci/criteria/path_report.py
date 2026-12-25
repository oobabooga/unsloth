"""Criteria: on a card treated as refused, the head trains like the base, in chunks only where no faster route takes the call."""
import json
TITLE = "Which attention path training takes on a refused Radeon arch"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def gates(obs):
    return [(f"{n}: all arms ran", bool((obs.get(n) or {}).get("arms")) and "loss" in (obs[n]["arms"].get("math_hf") or {}), str((obs.get(n) or {}).get("arms", {}).get("math_hf"))[:300]) for n in ("base", "head")]


def table(obs):
    rows = ["| state | arm | result |", "|---|---|---|"]
    for s, o in obs.items():
        for n, x in ((o or {}).get("arms") or {}).items():
            rows.append(f"| {s} | {n} | `{json.dumps(x)[:1800]}` |".replace("\n", " "))
    return "\n".join(rows)


def head_is_worse(base, head):
    bad = []
    b, h = base["arms"], head["arms"]
    for n in h:
        if "error" in h[n]:
            if "error" not in b.get(n, {}): bad.append(f"{n}: fails at head only")
        elif "loss" in h[n] and "loss" in b.get(n, {}):
            gap = max(abs(x - y) for x, y in zip(h[n]["loss"], b[n]["loss"]))
            if gap > 0.01: bad.append(f"{n}: loss moved {gap}")
    if any(s["all"]["chunked"] for s in h["tiled_default"].get("steps", [])): bad.append("chunked although the tiled kernel is on")
    if not h["tiled_default"].get("tiled", {}).get("calls"): bad.append("tiled kernel never ran")
    for n in ("math_hf", "math_unsloth_gc", "math_block_compile", "math_no_gc", "no_compile"):
        st = h[n].get("steps", [])
        if not st or not all(x["all"]["chunked"] for x in st[:4]): bad.append(f"{n}: a long step was not chunked")
        if any(x["all"]["chunked"] for x in st[4:]): bad.append(f"{n}: a short step was chunked")
        if max([x["peak_mib"] for x in st] or [9e9]) > 0.6 * max(x["peak_mib"] for x in b[n]["steps"]): bad.append(f"{n}: peak memory not down")
    for n, x in (h["fullgraph"].get("compile") or {}).items():
        if not x["ok"] and (b["fullgraph"].get("compile") or {}).get(n, {}).get("ok"): bad.append(f"fullgraph {n} breaks at head")
    return bool(bad), "; ".join(bad) or "same losses, tiled calls untouched, math calls chunked, fullgraph as before"


def state_is_fixed(name, o):
    return True, "report only"
