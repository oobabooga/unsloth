"""Criteria: what happens to one open-ended request in a small window, base versus head. Descriptive: only a run that ended in an error on head alone is worse."""
TITLE = "One open-ended request in a forced small window, sent as the app sends it"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; runs = o.get("runs") or []
        out.append((f"{s} finished its runs", bool(runs) and o.get("rc") == 0, f"rc {o.get('rc')}, {len(runs)} runs"))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
    return out
def table(obs):
    lines = ["| state | ctx | seed | legs | model requests | thought chars | answer chars | files | seconds | ended because |", "|" + "---|" * 10]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs", []): lines.append(f"| {s} | {r['effective']} | {r['seed']} | {len(r['legs'])} | {r['requests']} | {r['thought_chars']} | {len(r['answer'])} | {', '.join(r['files']) or '-'} | {r['secs']} | {r['stopped']} |")
    return "\n".join(lines)
def head_is_worse(base, head):
    bad = lambda o: sum(any(l.get("error") for l in r["legs"]) for r in (o or {}).get("runs", []))
    return bad(head) > bad(base), f"runs with an error: {bad(base)} -> {bad(head)}"
