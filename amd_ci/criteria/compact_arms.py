"""Criteria: right facts per tree, model and task (descriptive)."""
TITLE = "Where a look-up in the middle of a run goes"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [(f"{s} ran", bool((obs.get(s) or {}).get("rows")) and not any("BUDGET" in x for x in (obs.get(s) or {}).get("setup", [])), str((obs.get(s) or {}).get("setup"))[:900]) for s in ("base", "head")]


def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows") or []]; out = ["| tree | model | task | runs | right | of | calls | resets | s |", "|---|---|---|---|---|---|---|---|---|"]
    for k in dict.fromkeys((r["tree"], r["model"], r["task"]) for r in rows):
        g = [r for r in rows if (r["tree"], r["model"], r["task"]) == k]; t = lambda f: round(sum(r.get(f) or 0 for r in g)); out.append(f"| {k[0]} | {k[1].split('/')[-1]} | {k[2]} | {len(g)} | {t('correct')} | {t('n')} | {t('calls')} | {t('resets')} | {t('secs')} |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
