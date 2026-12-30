"""Criteria: everyday jobs done and commands failed, by version (descriptive)."""
TITLE = "Everyday jobs on Windows, by shell"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("head has rows", bool((obs.get("head") or {}).get("rows")), str((obs.get("head") or {}).get("setup"))[:1500])]


def table(obs):
    rows = (obs.get("head") or {}).get("rows") or []; arms = list(dict.fromkeys(r["arm"] for r in rows)); out = ["| model | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)]
    for m in dict.fromkeys(r["model"] for r in rows):
        c = [[r for r in rows if r["model"] == m and r["arm"] == x] for x in arms]; out.append(f"| {m.split('/')[-1]} | " + " | ".join(f"{sum(bool(r['right']) for r in g)}/{len(g)}, failed {sum(r['failed'] for r in g)} of {sum(r['commands'] for r in g)}" for g in c) + " |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
