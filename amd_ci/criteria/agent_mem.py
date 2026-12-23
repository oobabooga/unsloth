"""Criteria: what the always-on agent still knows, base versus head, a real model in a small window."""
TITLE = "The always-on agent with a real model: forgetting, corrections, planted instructions, casual facts, a 4K window, cut replies"
MODE = "regression"
NEEDS = ["gpu"]


def _by(o, when=None):
    return {(r["seed"], r["when"], r["key"]): bool(r["ok"]) for r in (o or {}).get("runs", []) if when in (None, r["when"])}


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished its runs", bool(o.get("runs")) and o.get("rc") == 0, f"rc {o.get('rc')}, {len(o.get('runs') or [])} checks"))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
    return out


def table(obs):
    whens = list(dict.fromkeys(r["when"] for s in ("base", "head") for r in (obs.get(s) or {}).get("runs", [])))
    lines = ["| when | base | head | right on head only | right on base only |", "|---|---|---|---|---|"]
    for w in whens + [None]:
        b, h = _by(obs.get("base"), w), _by(obs.get("head"), w)
        both = set(b) & set(h)
        lines.append(f"| {w or 'all'} | {sum(b.values())}/{len(b)} | {sum(h.values())}/{len(h)} | {sorted({k[2] for k in both if h[k] and not b[k]})} | {sorted({k[2] for k in both if b[k] and not h[k]})} |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = _by(base), _by(head)
    both = set(b) & set(h)
    win, loss = sum(h[k] and not b[k] for k in both), sum(b[k] and not h[k] for k in both)
    return loss > win + 3, f"right on head only {win}, on base only {loss}, of {len(both)}"
