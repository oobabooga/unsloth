"""Criteria: facts of removed turns, asked for with a cut and in later turns (descriptive)."""
TITLE = "What a compacted chat still knows in later turns"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs): return [("base has rows", bool((obs.get("base") or {}).get("rows")), str((obs.get("base") or {}).get("setup"))[:1500])]


def table(obs):
    out = ["| state | model | window | when | kind | questions | right | with a look-up | searched itself |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows") or []
        for k in dict.fromkeys((r["model"], r["ctx"], r["when"], r["kind"]) for r in rows):
            g = [r for r in rows if (r["model"], r["ctx"], r["when"], r["kind"]) == k]; out.append(f"| {s} | {k[0].split('/')[-1]} | {k[1]} | {k[2]} | {k[3]} | {len(g)} | {sum(r['ok'] for r in g)} | {sum(r['auto'] > 0 for r in g)} | {sum(bool(r['own']) for r in g)} |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
