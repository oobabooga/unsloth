"""Criteria: the one answer after a repeated search, several forms of the same chat, real models."""
TITLE = "The answer after a repeated search"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:500]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; kinds = ("goes on", "searches again", "other call", "text only")
    out = ["| model | request | variant | answers | " + " | ".join(kinds) + " | raw marker in the text |", "|" + "---|" * 9]
    for k in dict.fromkeys((r["model"], r["ask"], r["variant"]) for r in rows):
        g = [r for r in rows if (r["model"], r["ask"], r["variant"]) == k]; out.append(f"| {k[0].split('/')[-1]} | {k[1]} | {k[2]} | {len(g)} | " + " | ".join(str(sum(r["what"] == x for r in g)) for x in kinds) + f" | {sum(r['marker'] for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
