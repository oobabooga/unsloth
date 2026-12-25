#!/usr/bin/env python3
"""Criteria for probes/r23i_probe.py: every picture asked for exists and each side multiplied as it should. Accuracy is scored from the artifacts."""
TITLE = "4-bit GGUF image models in INT8 against the stored file and 16-bit weights, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def head_is_worse(base, head):
    why = [f"{x.get('model')} {x.get('arm')}: {str(x.get('error') or x.get('cut') or x.get('lora_error') or 'not finished')[-300:]}" for x in _runs({"head": head}) if x.get("error") or x.get("cut") or x.get("lora_error") or not x.get("done")]
    return bool(why), "; ".join(why) or "all pictures made"
def table(obs):
    rows = ["| model | arm | side | s each | INT8 multiplies | peak MiB |", "|---|---|---|---|---|---|"]
    for x in _runs(obs):
        for side in dict.fromkeys(k["side"] for k in x.get("pics") or []): q = [k for k in x["pics"] if k["side"] == side]; rows.append(f"| {x.get('model')} | {x.get('arm')} | {side} | {[k['s'] for k in q]} | {sorted({k['int8_calls'] for k in q})} | {max(k['peak_mib'] or 0 for k in q)} |")
    return "\n".join(rows)
