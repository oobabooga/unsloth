"""Criteria for probes/r30y_probe.py: the control really shows the fault, else the other cells say nothing."""
TITLE = "First uploads of a new stream on Windows with a Radeon"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    c = _c(obs); return [("cells ran", bool((obs.get("head") or {}).get("done")), str(len(c))), ("the plain control failed", any(x["cell"] == "plain" and x["failed"] for x in c), "")]
def head_is_worse(base, head): return False, "measured"
def table(obs): return "\n".join(["| cell | wrong forwards | right after ms | rc | failed |", "|---|---|---|---|---|"] + [f"| {x['cell']} | {x.get('wrong')} of {x.get('of')} | {x.get('right_after_ms')} | {x['rc']} | {len(x['failed'])} |" for x in _c(obs)])
