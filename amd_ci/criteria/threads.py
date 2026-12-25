"""Criteria: every run printed its numbers. They are read by hand."""
TITLE = "Speed of the document embedder by the size of its thread pool"
MODE = "regression"
NEEDS = []
def gates(obs):
    r = (obs.get("head") or {}).get("rows") or []
    return [("rows", any(x.startswith("THR") for x in r), f"{len(r)} rows"), ("nothing failed", not any(x.startswith("FAILED") for x in r), str([x[:300] for x in r if x.startswith("FAILED")])[:900])]
def table(obs): return "\n".join((obs.get("head") or {}).get("rows") or [])
def head_is_worse(base, head): return False, "descriptive"
