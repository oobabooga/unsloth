"""Criteria: right answers by placement (descriptive)."""
TITLE = "A line that says the passages are from the whole chat"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("head has rows", bool((obs.get("head") or {}).get("rows")), str((obs.get("head") or {}).get("setup"))[:1500])]


def table(obs):
    rows = (obs.get("head") or {}).get("rows") or []; arms = list(dict.fromkeys(r["arm"] for r in rows)); out = ["| set | model | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 2)]
    for k in dict.fromkeys((r["set"], r["model"]) for r in rows):
        c = [[r for r in rows if (r["set"], r["model"]) == k and r["arm"] == x] for x in arms]; out.append(f"| {k[0]} | {k[1].split('/')[-1]} | " + " | ".join(f"{sum(r['ok'] for r in g)}/{len(g)} ({sum(bool(r['calls']) for r in g)} calls)" for g in c) + " |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
