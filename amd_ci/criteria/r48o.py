"""The plain picture and the weights before and after LoRAs. base draws SDXL, head draws FLUX.2 klein 4B; both run main."""
TITLE = "The plain model after LoRAs, gfx1151"
MODE = "regression"
NEEDS = []
def _p(o): return (o or {}).get("pictures") or {}
def _bad(o): return [k for k, x in _p(o).items() if (x.get("weights") or {}).get("changed")]
def gates(obs):
    return [(f"{s}: ran to the end without an error", bool((obs.get(s) or {}).get("done")) and not (obs.get(s) or {}).get("error") and not (obs.get(s) or {}).get("errors"), str((obs.get(s) or {}).get("error") or (obs.get(s) or {}).get("errors"))[-800:]) for s in ("base", "head")]
def head_is_worse(base, head):
    bad = _bad(base) + _bad(head)
    return bool(bad), ("weights changed: " + ", ".join(bad))[:1200] if bad else "no weight changed in any session"
def table(obs):
    f = lambda q: f"{'same bytes' if q['same'] else q['mean']} (max {q['max']})" if q else "-"
    rows = ["| picture | s | compiled, waits, paused | to the first of its kind | to the last one | weights |", "|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for k, x in _p(obs.get(s)).items(): w = x.get("weights"); rows.append(f"| {k} | {x['s']} | {'compiled' in x['optims']}, {x['waiting']}, {x['paused']} | {f(x.get('to_first'))} | {f(x.get('to_last'))} | {str(w['changed']) + ' of ' + str(w['compared']) if w else '-'} |")
        for k, q in ((obs.get(s) or {}).get("far") or {}).items(): rows.append(f"| {k} | | | {f(q)} | | |")
    return "\n".join(rows)
