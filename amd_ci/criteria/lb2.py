"""Criteria: LongBench v2 questions answered right, base versus head."""
TITLE = "LongBench v2 through a small window"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")), f"{len((obs.get(s) or {}).get('rows') or [])} rows, {(obs.get(s) or {}).get('setup')}") for s in ("base", "head")]


def table(obs):
    lines = ["| state | window | questions | right | no letter | calls | resets | characters read | s | cut by time |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows") or []
        for c in sorted({r["ctx"] for r in rows}):
            rs = [r for r in rows if r["ctx"] == c]
            lines.append(f"| {s} | {c} | {len(rs)} | {sum(r['said'] == r['gold'] for r in rs)} | {sum(not r['said'] for r in rs)} | {sum(len(r['calls']) for r in rs)} | {sum(r['resets'] for r in rs)} | {sum(r['read'] for r in rs)} | {sum(r['secs'] for r in rs):.0f} | {sum(r['timeout'] for r in rs)} |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = ({r["id"]: r["said"] == r["gold"] for r in (o or {}).get("rows") or [] if r["ctx"] <= 16384} for o in (base, head))
    keys = set(b) & set(h)
    return False, f"right {sum(b[k] for k in keys)} -> {sum(h[k] for k in keys)} of {len(keys)} (descriptive)"
