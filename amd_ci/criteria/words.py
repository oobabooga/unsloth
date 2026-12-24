"""Criteria: tool descriptions in fewer words. Descriptive: the two states are two models with the same three arms."""
TITLE = "Tool descriptions in fewer words: is the right call still made?"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | thinking | descriptions | right | of | prompt tokens |", "|" + "---|" * 6]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s)
        for th in sorted({r["think"] for r in rows}):
            for arm in dict.fromkeys(r["arm"] for r in rows):
                rs = [r for r in rows if r["arm"] == arm and r["think"] == th]
                if rs: out.append(f"| {model} | {th} | {arm} | {sum(r['ok'] for r in rs)} | {len(rs)} | {sum(r['prompt'] or 0 for r in rs)/len(rs):.0f} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
