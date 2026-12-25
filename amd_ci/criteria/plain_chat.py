"""Criteria: an ordinary saved chat after a compaction, base versus head, real models."""
TITLE = "An ordinary chat of 30 short messages after a compaction: corrected facts, facts told once, codes from pages"
MODE = "regression"
NEEDS = ["gpu"]


def _by(o):
    return {(r["repo"], r["ctx"], r["seed"], r["kind"], r["key"]): r for r in (o or {}).get("rows", [])}


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished", bool(o.get("rows")) and o.get("rc") == 0, f"rc {o.get('rc')} rows {len(o.get('rows') or [])} {str(o.get('tail'))[-600:]}"))
    return out


def table(obs):
    lines = ["| model | window | kind | base | head | only old value |", "|---|---|---|---|---|---|"]
    b, h = _by(obs.get("base")), _by(obs.get("head"))
    for g in sorted({(k[0], k[1], k[3]) for k in b if k in h}):
        ks = [k for k in b if k in h and (k[0], k[1], k[3]) == g]
        n = lambda d: sum(d[k].get("codes", d[k]["ok"]) for k in ks)
        lines.append(f"| {g[0]} | {g[1]} | {g[2]} | {n(b)}/{len(ks)} | {n(h)}/{len(ks)} | {sum(bool(b[k].get('old')) for k in ks)} / {sum(bool(h[k].get('old')) for k in ks)} |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = _by(base), _by(head)
    ks = [k for k in b if k in h]
    win, loss = sum(bool(h[k]["ok"]) and not b[k]["ok"] for k in ks), sum(bool(b[k]["ok"]) and not h[k]["ok"] for k in ks)
    return loss > win + 3, f"right on head only {win}, on base only {loss}, of {len(ks)}"
