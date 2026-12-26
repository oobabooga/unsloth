"""Criteria: right answers after a long tool run by arm (descriptive)."""
TITLE = "Short messages after a long tool run"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("head has rows", bool((obs.get("head") or {}).get("rows")), str((obs.get("head") or {}).get("setup"))[:1500])]


def table(obs):
    rows = (obs.get("head") or {}).get("rows") or []; arms = list(dict.fromkeys(r["arm"] for r in rows)); out = ["| kind | model | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 2)]
    for k in dict.fromkeys((r["kind"], r["model"]) for r in rows):
        c = [[r for r in rows if (r["kind"], r["model"]) == k and r["arm"] == x] for x in arms]; out.append(f"| {k[0]} | {k[1].split('/')[-1]} | " + " | ".join(f"{sum(bool(r['ok']) for r in g)}/{len(g)}" for g in c) + " |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
