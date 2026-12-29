#!/usr/bin/env python3
"""A single file of one published model with companions of its sibling: the picture against the one of the model's own folder."""
TITLE = "Single files against their own model's folder, gfx1151"
MODE = "regression"
NEEDS = []
def _d(obs, state, name): return ((((obs.get(state) or {}).get("pictures") or {}).get(name) or {}).get("vs_folder") or {}).get("mean")
def gates(obs):
    out = []
    for s in ("base", "head"): o = obs.get(s) or {}; out.append((f"{s}: no error", not o.get("error") and not any("error" in x for x in (o.get("pictures") or {}).values()), str(o.get("error"))[-600:]))
    spread = _d(obs, "head", "raw_file_int8")
    out.append(("head: the Raw file draws the folder's picture as near as its INT8 form", None not in (_d(obs, "head", "raw_file"), spread) and _d(obs, "head", "raw_file") <= spread, str((_d(obs, "head", "raw_file"), spread))))
    return out
def head_is_worse(base, head):
    o = {"base": base, "head": head}; bad = [k for k in ("raw_file", "klein_file", "turbo_file_1", "turbo_file_4") if None not in (_d(o, "head", k), (head.get("base_vs_folder") or {}).get(k)) and _d(o, "head", k) > head["base_vs_folder"][k]["mean"] + 0.5]
    return bool(bad), str(bad)
def table(obs):
    h = obs.get("head") or {}; b = h.get("base_vs_folder") or {}; rows = ["| picture | base against the folder, mean of 255 | head | head: bytes changed |", "|---|---|---|---|"]
    for k, x in (h.get("pictures") or {}).items():
        v = x.get("vs_folder"); rows.append(f"| {k} | {(b.get(k) or {}).get('mean')} | {v and v['mean']} | {v and v['changed_bytes']} |")
    return "\n".join(rows)
