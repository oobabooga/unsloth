"""Criteria: how often a reply ends by itself with a thought and no answer. Descriptive: the two states are two models."""
TITLE = "Replies that end with a thought and no answer, in a 64K window"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | replies | a thought and no answer | cut by length | page not closed |", "|" + "---|" * 5]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", [])
        if rows: out.append(f"| {rows[0]['model']} | {len(rows)} | {sum(r['kind'] == 'bare' for r in rows)} | {sum(r['finish'] == 'length' for r in rows)} | {sum(not r['whole'] for r in rows)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
