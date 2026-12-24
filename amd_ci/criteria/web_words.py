"""Criteria: descriptions of web_search, right first calls per family. Descriptive: the two states are two halves of the models."""
TITLE = "What makes a model open the address it is given"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('rows') or [])} rows") for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; arms = list(dict.fromkeys(r["arm"] for r in rows)); out = ["| model | tools | " + " | ".join(arms) + " | of |", "|" + "---|" * (len(arms) + 3)]
    for m in dict.fromkeys(r["model"] for r in rows):
        for w in ("two", "all"):
            x = [r for r in rows if r["model"] == m and r["tools"] == w]
            if x: out.append(f"| {m} | {w} | " + " | ".join(str(sum(r["ok"] for r in x if r["arm"] == a)) for a in arms) + f" | {len(x) // len(arms)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
