#!/usr/bin/env python3
"""Criteria for probes/r38y_edit_probe.py: edits on the processor at several sizes; the pictures are judged by eye afterwards."""
TITLE = "Picture edits on the processor: seconds and memory by output size"
MODE = "differential"
NEEDS = []
def gates(obs):
    h = obs.get("head") or {}
    return [("edits ran on the processor", (h.get("status") or {}).get("device") == "cpu", str((h.get("status"), h.get("load_error"), h.get("error"), h.get("engine_install")))[:1200])]
def base_shows_defect(o): return bool((o or {}).get("skipped")), "not run on purpose"
def head_is_fixed(o):
    x = (o or {}).get("cells") or {}; return any(v.get("done") for v in x.values()), str(x)[:600]
def table(obs):
    h = obs.get("head") or {}; m = h.get("memory") or {}
    return "\n".join(["| edit | size | steps | s | own GiB | resident GiB |", "|---|---|---|---|---|---|"] + [f"| {k} | {v.get('size')} | {v.get('steps')} | {v.get('s')} | {(m.get(k) or {}).get('own')} | {(m.get(k) or {}).get('rss')} |" for k, v in (h.get("cells") or {}).items()])
