#!/usr/bin/env python3
"""Criteria for probes/r24f_probe.py: every measurement asked for is there. Pictures are scored from the artifacts."""
TITLE = "Text layers of INT8 image models, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def head_is_worse(base, head):
    why = [f"{x['word']}: {str(x.get('error') or x.get('cut') or 'pictures missing')[-300:]}" for x in _runs({"head": head}) if x.get("error") or x.get("cut") or (x["word"].startswith("pic") and len(x.get("pics") or []) < int(x["word"].split(":")[3]))]
    return bool(why), "; ".join(why) or "all measured"
def table(obs):
    rows = ["| run | result |", "|---|---|"]
    for x in _runs(obs): q = x.get("pics") or []; rows.append(f"| {x['word']} | " + (f"{len(q)} pictures, median {sorted(k['s'] for k in q)[len(q) // 2]} s, peak {max(k['peak'] for k in q)} MiB, text {x.get('text_layers')}, blocks {x.get('blocks')} {x.get('native')}" if q else str(x.get("err") or x.get("error"))[-500:].replace("\n", " ").replace("|", "/")) + " |")
    return "\n".join(rows)
