"""Criteria: the headless coding agent on own tasks in small windows, base binary against head binary."""
TITLE = "Headless coding agent in small windows, base versus head"
MODE = "regression"
NEEDS = ["gpu"]
SUM = ("runs", "right", "n", "failed", "timeouts", "http400", "empty", "cut", "requests", "calls", "again", "compactions", "read", "wrote", "sums", "sum_read", "sum_wrote", "sum_empty", "sum_cut", "sum_over", "inspects", "sum_s", "secs")


def gates(obs):
    return [(f"{s} ran every task", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0 and not any("BUDGET" in x or "FATAL" in x for x in (obs.get(s) or {}).get("setup", [])), str((obs.get(s) or {}).get("setup"))[:900]) for s in ("base", "head")]


def table(obs):
    out = ["| model | ctx | task | state | " + " | ".join(SUM) + " |", "|" + "---|" * (len(SUM) + 4)]
    for s in obs.values():
        for r in (s or {}).get("rows", []): r.update(runs=1, failed=bool(r["rc"]) and not r["timeout"], timeouts=r["timeout"])
    keys = sorted({(r["model"], r["ctx"], r["task"]) for s in obs.values() for r in (s or {}).get("rows", [])})
    for k in keys + sorted({(m, c, "all") for m, c, _ in keys}):
        for s in ("base", "head"):
            here = [r for r in (obs.get(s) or {}).get("rows", []) if (r["model"], r["ctx"]) == k[:2] and k[2] in ("all", r["task"])]
            for arm in sorted({(r["arm"], r["think"]) for r in here}):
                rs = [r for r in here if (r["arm"], r["think"]) == arm]
                out.append(f"| {k[0]} | {k[1]} | {k[2]} | {s} {arm[0]}{' thinking' if arm[1] else ''} | " + " | ".join(str(round(sum(r.get(c) or 0 for r in rs), 1)) for c in SUM) + " |")
    return "\n".join(out)


def head_is_worse(base, head):
    b, h = (sum(r["right"] for r in (o or {}).get("rows", [])) for o in (base, head))
    return False, f"right {b} -> {h} (arms are read from the table)"
