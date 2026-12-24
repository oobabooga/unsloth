"""Criteria: what web_search says about itself. Descriptive: the two states are different models with the same arms."""
TITLE = "Is an address the user gave opened?"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | thinking | texts | opened | searched | left alone | no call |", "|" + "---|" * 7]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", [])
        for m in dict.fromkeys(r["model"] for r in rows):
            for th in sorted({r["think"] for r in rows if r["model"] == m}):
                for arm in dict.fromkeys(r["arm"] for r in rows):
                    v = [r for r in rows if r["arm"] == arm and r["think"] == th and r["model"] == m]
                    c = [f"{sum(r['ok'] for r in v if r['kind'] == k)} of {sum(r['kind'] == k for r in v)}" for k in ("given", "search", "mentioned", "none")]
                    if v: out.append(f"| {m} | {th} | {arm} | " + " | ".join(c) + " |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
