"""Criteria: counts only."""
TITLE = "One test, 20 times on each side"
MODE = "regression"
NEEDS = []
def gates(obs): return [(f"{s} ran", (obs.get(s) or {}).get("runs") == 20 and not (obs.get(s) or {}).get("strange"), str({k: (obs.get(s) or {}).get(k) for k in ("runs", "runs_with_a_failure")})) for s in ("base", "head")]
def table(obs): return "\n".join(["| side | runs | runs with a failure |", "|---|---|---|"] + [f"| {s} | {(obs.get(s) or {}).get('runs')} | {(obs.get(s) or {}).get('runs_with_a_failure')} |" for s in ("base", "head")])
def head_is_worse(base, head): return False, "counts only"
