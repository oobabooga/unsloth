"""Criteria: wording of the note in the second request. Descriptive: the two states are two halves of the models."""
TITLE = "What the model says of a call that never ran"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('rows') or [])} rows") for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; arms = list(dict.fromkeys(r["arm"] for r in rows)); out = ["| model | " + " | ".join(arms) + " | of |", "|" + "---|" * (len(arms) + 2)]
    for m in dict.fromkeys(r["file"] for r in rows):
        x = [r for r in rows if r["file"] == m]; out.append(f"| {m} | " + " | ".join(str(sum(r["right"] for r in x if r["arm"] == a)) for a in arms) + f" | {sum(r['of'] for r in x) // len(arms)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
