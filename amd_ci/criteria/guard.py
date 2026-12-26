"""Criteria: three samplings for the smallest quants. Descriptive: the two states are two halves of the prompts."""
TITLE = "Loops of small quants under three samplings"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("runs", [])]; out = ["| model | arm | replies | loops | window | right | errors |", "|" + "---|" * 7]
    for k in sorted({(r["model"], r["arm"]) for r in rows}):
        g = [r for r in rows if (r["model"], r["arm"]) == k]; out.append(f"| {k[0]} | {k[1]} | {len(g)} | {sum(bool(r.get('loop')) for r in g)} | {sum(r.get('finish') == 'length' for r in g)} | {sum(bool(r.get('right')) for r in g)}/{sum(r.get('right') is not None for r in g)} | {sum('error' in r for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
