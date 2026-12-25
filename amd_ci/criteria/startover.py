"""Criteria: how a long call is shown to the model going on with it. Descriptive: the two states are two models with the same arms."""
TITLE = "A long call that goes on: how to show what stands before its end"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | cut | arm | replies | starts over | ended | parses | copies a mark |", "|" + "---|" * 8]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", [])
        for kinds in (("before", "earlier"), ("last", "last2")):
            for arm in dict.fromkeys(r["arm"] for r in rows):
                rs = [r for r in rows if r["arm"] == arm and r["kind"] in kinds]
                if rs: out.append(f"| {rs[0]['model']} | {kinds[0]} | {arm} | {len(rs)} | {sum(r['again'] for r in rs)} | {sum(r['ended'] for r in rs)} | {sum(bool(r['parses']) for r in rs)} | {sum(r['marks'] > 0 for r in rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
