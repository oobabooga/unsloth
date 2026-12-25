"""Criteria: paired unattended reading tasks, base versus head. Correct facts per (ctx, task, think, seed)."""
TITLE = "Unattended multi-reset reading tasks, base versus head"
MODE = "regression"
NEEDS = ["gpu"]
SUM = ("n", "correct", "ever", "final", "lost", "ignored", "unread", "calls", "rounds", "reached", "repeats", "resets", "secs", "cached", "processed", "prompt_s")


def _key(r):
    return (r["ctx"], r["task"], r["think"], r["seed"])


def _rows(o):
    for r in (o or {}).get("rows", []):
        t = [x for x in r.get("timings") or [] if x]
        r["cached"], r["processed"], r["prompt_s"] = sum(x[0] for x in t), sum(x[1] for x in t), sum(x[2] for x in t) / 1000
    return {_key(r): r for r in (o or {}).get("rows", [])}


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        rows = o.get("rows") or []
        out.append((f"{s} ran every task to the end", bool(rows) and o.get("rc") == 0 and not any("BUDGET" in x for x in o.get("setup", [])), f"rc {o.get('rc')}, {len(rows)} rows, {o.get('setup')}"))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:400]))
        out.append((f"{s} really compacted", s == "base" or any(r.get("temporary") for r in rows) or sum(r["resets"] for r in rows) > 0, f"{sum(r['resets'] for r in rows)} resets"))
    return out


def table(obs):
    states = [s for s in ("base", "head") if obs.get(s)]
    lines = ["| ctx | task | think | state | " + " | ".join(SUM) + " |", "|" + "---|" * (len(SUM) + 4)]
    groups = sorted({k[:3] for s in states for k in _rows(obs[s])})
    for g in groups + [("all", "all", "all")]:
        for s in states:
            rs = [r for k, r in _rows(obs[s]).items() if g[0] == "all" or k[:3] == g]
            lines.append(f"| {g[0]} | {g[1]} | {g[2]} | {s} | " + " | ".join(str(round(sum(r.get(c) or 0 for r in rs), 1)) for c in SUM) + " |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = _rows(base), _rows(head)
    keys = sorted(set(b) & set(h), key=str)
    win = sum(h[k]["correct"] > b[k]["correct"] for k in keys)
    loss = sum(h[k]["correct"] < b[k]["correct"] for k in keys)
    cb, ch, n = sum(b[k]["correct"] for k in keys), sum(h[k]["correct"] for k in keys), sum(b[k]["n"] for k in keys)
    return ch < cb - max(2, 0.05 * n) and loss > win, f"facts correct {cb} -> {ch} of {n}; paired runs {win} better, {loss} worse, {len(keys) - win - loss} tied"
