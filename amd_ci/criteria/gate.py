"""Criteria: rows of the offline search (descriptive)."""
TITLE = "When is a match good enough"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("base has rows", bool((obs.get("base") or {}).get("rows")), str((obs.get("base") or {}).get("setup"))[:600])]


def table(obs): return f"{len((obs.get('base') or {}).get('rows') or [])} rows"


def head_is_worse(base, head): return False, "descriptive"
