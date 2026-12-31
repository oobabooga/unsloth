#!/usr/bin/env python3
"""Criteria for probes/r45h_probe.py: every cell that ran loaded its file and drew at the asked size."""
TITLE = "Full-size GGUF files of image and video models on gfx1151: they load and draw"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _drawn(x): return {**(x.get("pictures") or {}), **(x.get("clips") or {})}
def gates(obs):
    h = obs.get("head") or {}; s = h.get("cells") or {}
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-500:]), ("something was drawn", any("std" in y for x in s.values() for y in _drawn(x).values()), str(list(s)))]
def head_is_worse(base, head):
    bad = {k: x.get("error") or [y.get("error") for y in _drawn(x).values() if y.get("error")] for k, x in (head.get("cells") or {}).items() if x.get("error") or any(y.get("error") for y in _drawn(x).values())}
    return bool(bad), str(bad or "every cell that ran drew")[:900]
def table(obs):
    h = obs.get("head") or {}; o = [f"{h.get('min')} min, disk {h.get('disk_free_gb')} GB, RAM {h.get('ram_free_gb')} GB", "", "| cell | load s | fetched GB | drawn | s | s per step | size | note |", "|---" * 8 + "|"]
    for k, x in (h.get("cells") or {}).items():
        for n, y in (_drawn(x) or {"-": {}}).items(): o.append(f"| {k} | {x.get('load_s_with_download')} | {x.get('fetched_gb')} | {n} | {y.get('s')} | {y.get('step_s_median')} | {y.get('size')} | {str(x.get('skipped') or x.get('error') or y.get('error') or y.get('sound') or '')[:200].replace('|', '/')} |")
    return "\n".join(o)
