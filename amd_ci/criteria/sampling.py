"""Criteria: two sampling settings for one model with Thinking on. Descriptive; the rows are read by hand."""
TITLE = "Sampling with Thinking on"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('rows') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | arm | kind | right | of | s |", "|---|---|---|---|---|---|"]; D = {}
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("rows", []): D.setdefault((r["model"], r["arm"], r.get("kind") or r["task"]), []).append(r)
    for (m, a, k), x in sorted(D.items()): out.append(f"| {m} | {a} | {k} | {sum(r['correct'] for r in x)} | {sum(r['n'] for r in x)} | {sum(r['secs'] for r in x):.0f} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
