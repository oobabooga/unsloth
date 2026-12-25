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
    if not any(s["all"]["chunked"] for s in h["math_hf"].get("steps", [])): bad.append("math arm never chunked")
    for n, x in (h["fullgraph"].get("compile") or {}).items():
        if not x["ok"] and (b["fullgraph"].get("compile") or {}).get(n, {}).get("ok"): bad.append(f"fullgraph {n} breaks at head")
    return bool(bad), "; ".join(bad) or "same losses, tiled calls untouched, math calls chunked, fullgraph as before"


def state_is_fixed(name, o):
    return True, "report only"
