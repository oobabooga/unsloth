#!/usr/bin/env python3
"""Criteria for probes/r24r_probe.py: every measurement asked for is there, each arm ran its own code. Pictures and times are scored from the artifacts."""
TITLE = "FLUX.2 klein 4B, INT8 chosen, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def _bad(x):
    if x.get("error") or x.get("cut") or not x.get("done"): return str(x.get("error") or x.get("cut") or "not finished")[-300:]
    want = [] if x["arm"].startswith("ref") else ["act1/rot256"] if x["arm"].startswith(("o", "wa", "wz")) else ["act0/rot0"]
    return "" if all(L["blocks"] == want for L in x["loads"]) else f"wrong build {[L['blocks'] for L in x['loads']]}"
def head_is_worse(base, head):
    why = [f"{x['word']}: {_bad(x)}" for x in _runs({"head": head}) if _bad(x)]
    return bool(why), "; ".join(why) or "all measured"
def table(obs):
    rows = ["| run | loads (s) | pictures (s) | peak MiB | build |", "|---|---|---|---|---|"]
    for x in [y for y in _runs(obs) if y.get("kind") != "start" or y.get("error")]: q = x.get("pics") or []; rows.append(f"| {x['word']} {x.get('step', '')} | {[L['s'] for L in x.get('loads', [])]} | {[k['s'] for k in q][:8]} | {max([k['peak'] for k in q] or [0])} | {[L['blocks'] for L in x.get('loads', [])]} {str(x.get('error') or x.get('lora_errors') or '')[-300:]} |".replace("\n", " "))
    for arm in ("wa", "on", "wz", "oz"):
        k = [x for x in _runs(obs) if str(x.get("word", "")).startswith("start:" + arm)]
        if k: rows.append(f"| new starts {arm}: {len(k)}, hung {sum('HUNG' in str(x.get('error')) for x in k)} | {sorted(x.get('ready_since_start_s') or 0 for x in k)} | | | |")
    return "\n".join(rows)
