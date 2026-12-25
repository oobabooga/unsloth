#!/usr/bin/env python3
"""Criteria for probes/r26y_probe.py: every start ran, the branch keeps its answers after an update of other code and asks again after a kernel edit."""
TITLE = "Stored INT8 attention answers after an update, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _s(obs): return (obs.get("head") or {}).get("starts") or []
def gates(obs): return [("probe ran", bool(_s(obs)), "")]
def head_is_worse(base, head):
    s = _s({"head": head}); why = [f"{x['what']} {x['side']}: {x['error'][-300:]}" for x in s if x.get("error")]
    b = {x["what"]: x for x in s if x["side"] == "branch" and not x.get("error")}
    why += [f"{w}: asked again" for w, x in b.items() if w.startswith("other") and (x["ltx_asked"] or x["h3_asked"])]
    if "kernel line" in b and "check" not in b["kernel line"]["ltx_asked"]: why.append("kernel line: not asked again")
    return bool(why) or len(s) != 16, "; ".join(why) or f"{len(s)} starts"
def table(obs):
    return "\n".join(["| start | side | LTX-2.5 check s | asked | H3 video check s | asked, race stored |", "|---|---|---|---|---|---|"] + [f"| {x['what']} | {x['side']} | {x.get('ltx_s')} | {x.get('ltx_asked')} | {x.get('h3_s')} | {x.get('h3_asked')}, {x.get('h3_stored')} |" for x in _s(obs)])
