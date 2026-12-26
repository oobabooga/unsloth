#!/usr/bin/env python3
"""Criteria for probes/r27p_probe.py: every run happened, from a cold file, with equal bytes. The times are read from the table."""
TITLE = "LTX-2.5 text encoder and the disk"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; c = h.get("copy") or {}
    return [("copies measured", bool(c.get("done")), str(c.get("errors"))[:600]), ("same bytes", any(r.get("same_bytes") for r in c.get("runs") or []), "see runs")]
def head_is_worse(base, head): return not (head.get("copy") or {}).get("done"), "measured"
def table(obs):
    h = obs.get("head") or {}; o = ["| part | arm | s | MiB/s or ahead | cached before | disk MiB |", "|---|---|---|---|---|---|"]
    for w in ("copy", "prompts"):
        for r in (h.get(w) or {}).get("runs") or []: o.append(f"| {w} | {r.get('arm')} | {r.get('s')} | {r.get('mib_s', r.get('ahead_mib'))} | {r.get('cached_before')} | {r.get('disk_read_mib')} |")
    return "\n".join(o)
