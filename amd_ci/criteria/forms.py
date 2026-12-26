"""Criteria: the next step at recorded points, several forms of the same chat, real models."""
TITLE = "The next step after a shortened call"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:500]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; out = ["| model | set | form | answers | errors | mean prompt |", "|---|---|---|---|---|---|"]
    for k in dict.fromkeys((r["model"], r["kind"], r["form"]) for r in rows):
        g = [r for r in rows if (r["model"], r["kind"], r["form"]) == k]; ok = [r for r in g if not r.get("err")]; out.append(f"| {k[0].split('/')[-1]} | {k[1]} | {k[2]} | {len(ok)} | {len(g) - len(ok)} | {sum(r['prompt'] or 0 for r in ok) / max(1, len(ok)):.0f} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
