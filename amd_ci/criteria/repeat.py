"""Criteria: one answer at recorded prompts where a call was repeated, real models."""
TITLE = "The answer after a repeated call"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:500]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; kinds = ("same call", "an earlier call", "other call", "text", "cut", "empty", "error")
    out = ["| model | group | form | answers | good | " + " | ".join(kinds) + " |", "|" + "---|" * 12]
    for k in dict.fromkeys((r["model"], r.get("group"), r["form"]) for r in rows):
        g = [r for r in rows if (r["model"], r.get("group"), r["form"]) == k]; out.append(f"| {k[0].split('/')[-1]} | {k[1]} | {k[2]} | {len(g)} | {sum(bool(r.get('good')) for r in g)} | " + " | ".join(str(sum(r["what"] == x for r in g)) for x in kinds) + " |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
