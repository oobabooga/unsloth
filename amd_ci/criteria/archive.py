"""Criteria: every scripted run gave a row. The numbers are read by hand."""
TITLE = "Seconds to the first token around the first compaction"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    h = obs.get("head") or {}; rows = h.get("rows") or []
    return [("both arms have rows", {"main", "main2", "late"} <= {r["label"] for r in rows}, f"{len(rows)} rows, {str([x[:200] for x in h.get('setup', [])])[:600]}"), ("nothing failed", not any("FAILED" in x for x in h.get("setup", [])), str([x[:300] for x in h.get("setup", []) if "FAILED" in x])[:900])]
def table(obs): return f"{len((obs.get('head') or {}).get('rows') or [])} rows"
def head_is_worse(base, head): return False, "descriptive"
