"""Criteria: a notice in the middle of a tool run, base versus head, real model and Studio's own loop."""
TITLE = "A notice in the middle of a tool run"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")] + [(f"{s}: the notice was reached", sum(bool(r["hit"]) for r in (obs.get(s) or {}).get("rows", [])) > 0, "") for s in ("base", "head")]
def table(obs):
    out = ["| state | model | think | case | runs | right | read at the next request | kept | read in all | errors |", "|" + "---|" * 10]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows", [])
        for key in dict.fromkeys((r["model"], r["think"], r["case"]) for r in rows):
            g = [r for r in rows if (r["model"], r["think"], r["case"]) == key and r["hit"]]
            if g: out.append(f"| {s} | {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {len(g)} | {sum(r['right'] for r in g)}/{sum(r['of'] for r in g)} | {sum(r['read'] or 0 for r in g) // len(g)} | {sum(r['kept'] or 0 for r in g) // len(g)} | {sum(r['read_all'] for r in g)} | {sum(bool(r['error']) or r['stopped'] for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
