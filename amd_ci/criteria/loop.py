"""Criteria: a notice in the middle of a tool run, several versions on one host, real model and Studio's own loop."""
TITLE = "A notice in the middle of a tool run"
MODE = "regression"
NEEDS = ["gpu"]
def rows_of(obs, talk): return [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", []) if ((r["case"] in ("talk", "list")) if talk else r["case"] not in ("talk", "list"))]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:600]) for s in ("base", "head")] + [(f"{s}: the notice was reached", sum(bool(r.get("hit")) for r in (obs.get(s) or {}).get("rows", [])) > 0, "") for s in ("base", "head")]
def table(obs):
    out = ["| version | model | think | case | runs | notice stands in | right | read at the next request | kept | read in all | errors |", "|" + "---|" * 11]; rows = rows_of(obs, False)
    for key in dict.fromkeys((r["arm"], f"{r['model']} {r['ctx']}", r["think"], r["case"]) for r in rows):
        g = [r for r in rows if (r["arm"], f"{r['model']} {r['ctx']}", r["think"], r["case"]) == key and r["hit"]]; place = [str(r["place"]).split(":")[0] for r in g]
        if g: out.append(f"| {key[0]} | {key[1].split('/')[-1]} | {key[2]} | {key[3]} | {len(g)} | {' '.join(f'{p}:{place.count(p)}' for p in dict.fromkeys(place))} | {sum(r['right'] for r in g)}/{sum(r['of'] for r in g)} | {sum(r['read'] or 0 for r in g) // len(g)} | {sum(r['kept'] or 0 for r in g) // len(g)} | {sum(r['read_all'] for r in g)} | {sum(bool(r['error']) or r['stopped'] for r in g)} |")
    out += ["", "| version | model | chats | turns finished | chats with an error |", "|---|---|---|---|---|"]; rows = [r for r in rows_of(obs, True) if r["case"] == "talk"]
    for key in dict.fromkeys((r["arm"], f"{r['model']} {r['ctx']}") for r in rows):
        g = [r for r in rows if (r["arm"], f"{r['model']} {r['ctx']}") == key]; out.append(f"| {key[0]} | {key[1].split('/')[-1]} | {len(g)} | {sum(r['finished'] for r in g)}/{sum(len(r['turns']) for r in g)} | {sum(any(t['error'] for t in r['turns']) for r in g)} |")
    out += ["", "| version | model | lists | searches made | code words told | all four told | errors |", "|" + "---|" * 7]; rows = [r for r in rows_of(obs, True) if r["case"] == "list"]
    for key in dict.fromkeys((r["arm"], r["model"]) for r in rows):
        g = [r for r in rows if (r["arm"], r["model"]) == key]; out.append(f"| {key[0]} | {key[1].split('/')[-1]} | {len(g)} | {sum(r['searches'] for r in g)}/{4 * len(g)} | {sum(r['right'] for r in g)}/{4 * len(g)} | {sum(r['right'] == 4 for r in g)} | {sum(bool(r['error']) for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
