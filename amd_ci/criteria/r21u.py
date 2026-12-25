#!/usr/bin/env python3
"""Criteria for probes/r21u_probe.py: every picture asked for exists and each arm computed in its format. Accuracy is scored from the artifacts."""
TITLE = "Qwen-Image 4-bit GGUF in float32 against float16 multiplies, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def head_is_worse(base, head):
    why = [f"{x.get('model')} {x.get('arm')}: {str(x.get('error') or x.get('cut') or 'pictures missing')[-300:]}" for x in _runs({"head": head}) if x.get("error") or x.get("cut") or len(x.get("pics") or []) < x.get("asked", 1)]
    return bool(why), "; ".join(why) or "all pictures made"
def table(obs):
    rows = ["| model | arm | pictures | s each | float16 multiplies each | layers | denoiser MiB |", "|---|---|---|---|---|---|---|"]
    for x in _runs(obs): q = x.get("pics") or []; rows.append(f"| {x.get('model')} | {x.get('arm')} | {len(q)} | {[k['s'] for k in q]} | {sorted({k['fp16_multiplies'] for k in q})} | {x.get('layers')} | {sorted({k['denoise_mib'] or 0 for k in q})} |")
    return "\n".join(rows)
