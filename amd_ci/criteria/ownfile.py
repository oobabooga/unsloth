"""Criteria: a web search for the own file. Descriptive: the two states are two models with the same three arms."""
TITLE = "A model searched the web for its own file: what does it do next?"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    kinds = ["reads it", "edits it", "writes it", "searches again", "long call or thought", "other", "error"]
    out = ["| model | ending | " + " | ".join(kinds) + " | of |", "|" + "---|" * (len(kinds) + 3)]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s)
        for arm in dict.fromkeys(r["arm"] for r in rows):
            rs = [r for r in rows if r["arm"] == arm]
            out.append(f"| {model} | {arm} | " + " | ".join(str(sum(r["kind"] == k for r in rs)) for k in kinds) + f" | {len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
