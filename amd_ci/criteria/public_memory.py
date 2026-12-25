"""Criteria: public benchmark questions answered right, before versus after (descriptive)."""
TITLE = "Where the answer to a question about a long chat is lost"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("rows")), f"{len((obs.get(s) or {}).get('rows') or [])} rows, {(obs.get(s) or {}).get('setup')}") for s in ("base", "head")]


def table(obs):
    lines = ["| arm | data | window | questions | right | calls | compactions | new prompt tokens | cached | s | cut by time | errors |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows") or []]
    for k in dict.fromkeys((r["arm"], r["data"], r["ctx"]) for r in rows):
        rs = [r for r in rows if (r["arm"], r["data"], r["ctx"]) == k]; n = lambda f: sum(f(r) for r in rs)
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {n(lambda r: r['ok'])} | {n(lambda r: r['calls'])} | {n(lambda r: r['compactions'])} | {n(lambda r: r['prompt_new'])} | {n(lambda r: r['prompt_cached'])} | {n(lambda r: r['secs']):.0f} | {n(lambda r: r['timeout'])} | {n(lambda r: bool(r['err']))} |")
    return "\n".join(lines)


def head_is_worse(base, head):
    b, h = ({(r["data"], r["ctx"], r["id"]): r["ok"] for r in (o or {}).get("rows") or [] if r["arm"] in ("before", "after")} for o in (base, head)); keys = set(b) & set(h)
    return False, f"right {sum(b[k] for k in keys)} -> {sum(h[k] for k in keys)} of {len(keys)} (descriptive)"
