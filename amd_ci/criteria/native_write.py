"""Criteria: what one open-ended writing request comes to on a transformers model, base versus head."""
TITLE = "One writing request in a small window on a transformers model"
MODE = "regression"
NEEDS = ["gpu"]
COLS = ("ctx", "task", "seed", "requests", "cut", "taken_up", "tools", "resets", "secs", "timeout", "err")
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; rows = o.get("rows") or []
        out.append((f"{s} finished its runs", bool(rows) and o.get("rc") == 0, f"rc {o.get('rc')}, {len(rows)} runs"))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
    return out
def table(obs):
    lines = ["| state | " + " | ".join(COLS) + " | right of 14 | files |", "|" + "---|" * (len(COLS) + 3)]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("rows", []): lines.append(f"| {s} | " + " | ".join(str(r.get(c))[:80] for c in COLS) + f" | {(r.get('score') or {}).get('right')} | {({k: len(v) for k, v in r['files'].items()})} |")
    return "\n".join(lines)
def head_is_worse(base, head):
    bad = lambda o: sum(bool(r["err"]) for r in (o or {}).get("rows", []))
    right = lambda o: sum((r.get("score") or {}).get("right") or 0 for r in (o or {}).get("rows", []))
    return bad(head) > bad(base), f"functions right: {right(base)} -> {right(head)}; runs with an error: {bad(base)} -> {bad(head)}"
