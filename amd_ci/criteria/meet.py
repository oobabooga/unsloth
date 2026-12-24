"""Criteria: how much of the reference answers about real meetings comes back, base versus head."""
TITLE = "Real meetings through a small window"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")), f"{len((obs.get(s) or {}).get('rows') or [])} rows, {(obs.get(s) or {}).get('setup')}") for s in ("base", "head")]


def table(obs):
    lines = ["| state | window | kind | questions | words % | word pairs % | pair score % | names % | answer words | calls | resets | s | cut by time |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    mean = lambda rs, k: 100 * sum(r[k] for r in rs if r[k] is not None) / max(1, sum(r[k] is not None for r in rs))
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows") or []
        for c, k in sorted({(r["ctx"], r["kind"]) for r in rows}):
            rs = [r for r in rows if (r["ctx"], r["kind"]) == (c, k)]
            lines.append(f"| {s} | {c} | {k} | {len(rs)} | {mean(rs, 'words'):.1f} | {mean(rs, 'pairs'):.1f} | {mean(rs, 'f2'):.1f} | {mean(rs, 'names'):.1f} | {mean(rs, 'length') / 100:.0f} | {sum(len(r['calls']) for r in rs)} | {sum(r['resets'] for r in rs)} | {sum(r['secs'] for r in rs):.0f} | {sum(r['timeout'] for r in rs)} |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = ({(r["ctx"], r["id"]): r["words"] for r in (o or {}).get("rows") or []} for o in (base, head)); keys = set(b) & set(h)
    return False, f"words {sum(b[k] for k in keys):.2f} -> {sum(h[k] for k in keys):.2f} of {len(keys)} (descriptive)"
