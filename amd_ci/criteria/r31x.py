#!/usr/bin/env python3
"""Criteria for probes/r31x_probe.py: both trees loaded; the times are read afterwards."""
TITLE = "Linux, Radeon 8060S: image model load beside another program on the card"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]
def _beside(o): return [x["load_s"] for x in (o.get("runs") or [])[2:] if x["beside"]]
def gates(obs): return [(f"{k} loaded", len((obs.get(k) or {}).get("runs") or []) == 12 and not (obs.get(k) or {}).get("error"), str((obs.get(k) or {}).get("error"))[-600:]) for k in ("base", "head")]
def _waits(o): return any(float(l.split()[2]) >= 0.9 for l in (o.get("settles") or []))
def base_shows_defect(b): return _waits(b), str(b.get("settles"))
def head_is_fixed(h): return bool(h.get("runs")), str(h.get("settles"))
def table(obs): return "\n".join(f"{k}: beside {_beside(obs.get(k) or {})}, free {[x['load_s'] for x in ((obs.get(k) or {}).get('runs') or []) if not x['beside']]}\n\n{(obs.get(k) or {}).get('settles')}\n" for k in ("base", "head"))
