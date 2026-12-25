#!/usr/bin/env python3
"""Criteria for probes/r25e_probe.py: every measurement asked for is there, each arm ran its own code. Pictures and times are scored from the artifacts."""
TITLE = "Z-Image-Turbo INT8, prompt layer, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def _bad(x):
    if x.get("error") or x.get("cut") or not x.get("done"): return str(x.get("error") or x.get("cut") or "not finished")[-300:]
    ref = x["arm"].startswith("ref"); want = [] if ref else ["act1/rot256"]; text = "NativeWeightOnlyLinear" if x["arm"].startswith("off") else "Linear"
    return "" if all(L["blocks"] == want and L["text"] == text for L in x["loads"]) else f"wrong build {[(L['blocks'], L['text']) for L in x['loads']]}"
def head_is_worse(base, head):
    why = [f"{x['word']}: {_bad(x)}" for x in _runs({"head": head}) if _bad(x)]
    return bool(why), "; ".join(why) or "all measured"
def table(obs):
    rows = ["| run | loads (s) | pictures (s) | peak MiB | build |", "|---|---|---|---|---|"]
    for x in _runs(obs): q = x.get("pics") or []; rows.append(f"| {x['word']} {x.get('step', '')} | {[L['s'] for L in x.get('loads', [])]} | {[k['s'] for k in q][:8]} | {max([k['peak'] for k in q] or [0])} | {[L['blocks'] for L in x.get('loads', [])]} {str(x.get('error') or x.get('lora_errors') or '')[-300:]} |".replace("\n", " "))
    return "\n".join(rows)
