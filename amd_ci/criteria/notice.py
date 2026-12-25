"""Criteria: the places of a notice in a tool run. Both states run the same code, so nothing is judged but that it ran."""
TITLE = "Place of a notice in the middle of a tool run"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")]
def table(obs):
    out = ["| state | model | think | case | form | runs | right | first step new / repeat / answer | repeats | processed |", "|" + "---|" * 10]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows", [])
        for key in dict.fromkeys((r["model"], r["think"], r["case"], r["form"]) for r in rows):
            g = [r for r in rows if (r["model"], r["think"], r["case"], r["form"]) == key]
            out.append(f"| {s} | {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {key[3]} | {len(g)} | {sum(r['right'] for r in g)}/{sum(r['of'] for r in g)} | {' / '.join(str(sum(r['first'] == k for r in g)) for k in ('new', 'repeat', 'answer'))} | {sum(r['repeats'] for r in g)} | {sum(r['prompt_n'] for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
