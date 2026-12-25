#!/usr/bin/env python3
"""Criteria for probes/r24rh_probe.py: with the fix every start ends its load; the other arms are counted."""
TITLE = "New Studio starts, first INT8 image load, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return [x for x in (obs.get("head") or {}).get("runs") or [] if not x.get("first")]
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def head_is_worse(base, head):
    bad = [x["tag"] for x in _runs({"head": head}) if x["arm"] in "fu" and x.get("phase") != "ready"]
    return bool(bad), f"with the fix not loaded: {bad}" if bad else "every load with the fix ended"
def table(obs):
    rows = ["| arm | mode | starts | loaded | stood still | other | load s | quit s |", "|---|---|---|---|---|---|---|---|"]; R = _runs(obs)
    for k in dict.fromkeys((x["arm"], x["mode"]) for x in R):
        q = [x for x in R if (x["arm"], x["mode"]) == k]; ok = [x for x in q if x.get("phase") == "ready"]; hung = [x for x in q if x.get("hung")]
        rows.append(f"| {k[0]} | {k[1]} | {len(q)} | {len(ok)} | {len(hung)} | {[str(x.get('error') or x.get('progress'))[:120] for x in q if x not in ok and x not in hung]} | {[x['load_s'] for x in ok]} | {[x.get('quit_s') for x in ok]} | {[x.get('quit_s') for x in ok]} |")
    return "\n".join(rows)
