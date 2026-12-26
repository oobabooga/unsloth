"""Criteria: time of the rule (descriptive)."""
TITLE = "Time of the rule"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("head has rows", bool((obs.get("head") or {}).get("rows")), str((obs.get("head") or {}).get("setup"))[:1500])]


def table(obs): return "\n".join((obs.get("head") or {}).get("rows") or [])


def head_is_worse(base, head): return False, "descriptive"
