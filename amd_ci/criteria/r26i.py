#!/usr/bin/env python3
"""Criteria for probes/r26i_probe.py: every run asked for finished, on its own tree, without a download in a timed run."""
TITLE = "A request of 4 against single pictures, and the first clip against later ones, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def _bad(x):
    if x.get("error") or x.get("cut") or not x.get("done"): return str(x.get("error") or x.get("cut") or "not finished")[-300:]
    if not x.get("change"): return "wrong tree"
    return "" if x["arm"] == "fetch" or x.get("fetched_mib", 1) < 1 else f"downloaded {x.get('fetched_mib')} MiB in a timed run"
def head_is_worse(base, head):
    why = [f"{x['word']}: {_bad(x)}" for x in _runs({"head": head}) if _bad(x)]
    return bool(why), "; ".join(why) or "all measured"
def table(obs):
    rows = ["| run | single (s) | request of 4 (s per picture) | peak MiB single / 4 | clips |", "|---|---|---|---|---|"]
    for x in _runs(obs):
        q = [k for k in x.get("pics") or [] if not k["name"].startswith("warm")]; s, b = [k for k in q if k["n"] == 1], [k for k in q if k["n"] > 1]
        rows.append(f"| {x['word']} | {[k['per_picture_s'] for k in s]} | {[k['per_picture_s'] for k in b]} | {max([k['peak_mib'] for k in s] or [0])} / {max([k['peak_mib'] for k in b] or [0])} | {[(c['name'], c['s'], c['px'], c['after']['counts'].get('routed'), c['after']['counts'].get('fallback_cold')) for c in x.get('clips') or []]} {str(x.get('error') or '')[-200:]} |".replace("\n", " "))
    return "\n".join(rows)
