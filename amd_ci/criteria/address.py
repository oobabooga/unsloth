"""Criteria: a search for an address. Descriptive: the two states are two models with the same three arms."""
TITLE = "A model searched for an address: does it open it next?"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | thinking | first call | ending | opened | of |", "|" + "---|" * 6]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s)
        for th in sorted({r["think"] for r in rows}):
            for name in dict.fromkeys(r["name"] for r in rows):
                for arm in dict.fromkeys(r["arm"] for r in rows):
                    rs = [r for r in rows if r["arm"] == arm and r["think"] == th and r["name"] == name]
                    if rs: out.append(f"| {model} | {th} | {name} | {arm} | {sum(r['ok'] for r in rs)} | {len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
