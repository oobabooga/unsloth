#!/usr/bin/env python3
"""Criteria for probes/tvdl_probe.py."""
TITLE = "Library loads beside the Radeon build threads"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("probe ran", bool(_r(obs)), "")]
def head_is_worse(base, head):
    bad = [x["tag"] for x in _r({"head": head}) if x["mode"] in ("both", "fix") and not x.get("ok")]
    return bool(bad), f"stood still or failed: {bad}" if bad else "every start ended"
def table(obs):
    rows = ["| mode | delay ms | runs | ended | hung | failed |", "|---|---|---|---|---|---|"]; R = _r(obs)
    for k in dict.fromkeys(x["tag"].rsplit("_", 1)[0] for x in R):
        q = [x for x in R if x["tag"].rsplit("_", 1)[0] == k]; m, d = k.split("_")
        rows.append(f"| {m} | {d} | {len(q)} | {sum(bool(x.get('ok')) for x in q)} | {sum(bool(x['hung']) for x in q)} | {sum(not x.get('ok') and not x['hung'] for x in q)} |")
    return "\n".join(rows)
