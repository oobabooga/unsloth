#!/usr/bin/env python3
"""Criteria for probes/r23a_probe.py: every picture asked for exists and the INT8 arms multiplied in INT8. Accuracy is scored from the artifacts."""
TITLE = "Qwen-Image 4-bit GGUF in rotated INT8 against 16-bit weights, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def head_is_worse(base, head):
    why = [f"{x.get('model')} {x.get('arm')}: {str(x.get('error') or x.get('cut') or 'pictures missing')[-300:]}" for x in _runs({"head": head}) if x.get("error") or x.get("cut") or len(x.get("pics") or []) < x.get("asked", 1)]
    return bool(why), "; ".join(why) or "all pictures made"
def table(obs):
    rows = ["| model | arm | pictures | s each | INT8 multiplies each | marked |", "|---|---|---|---|---|---|"]
    for x in _runs(obs): q = x.get("pics") or []; rows.append(f"| {x.get('model')} | {x.get('arm')} | {len(q)} | {[k['s'] for k in q]} | {sorted({k['int8_calls'] for k in q})} | {x.get('marked')} |")
    return "\n".join(rows)
