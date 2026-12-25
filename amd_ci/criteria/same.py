"""Criteria: the next step after equal results from calls that differ."""
TITLE = "The next step after the same long result again"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:300]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; K = list(dict.fromkeys(r["what"] for r in rows)); out = ["| state | form | n | " + " | ".join(K) + " |", "|" + "---|" * (3 + len(K))]
    for k in dict.fromkeys((r["state"], r["form"]) for r in rows):
        g = [r for r in rows if (r["state"], r["form"]) == k]; out.append(f"| {k[0]} | {k[1]} | {len(g)} | " + " | ".join(str(sum(r["what"] == x for r in g)) for x in K) + " |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
