"""Criteria: chats of several turns with thinking on, base versus head."""
TITLE = "Earlier thoughts in chats of several turns"
MODE = "regression"
NEEDS = ["gpu"]
K = ("right", "of", "secs", "wrote", "read", "cached", "read_s", "steps", "cuts", "breaks", "notices", "lost", "notice_read", "errs")
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")] + [("both sides ran the same chats", len({frozenset((r["model"], r["ctx"], r["case"], r["seed"]) for r in (obs.get(s) or {}).get("rows", [])) for s in ("base", "head")}) == 1, "")]
def table(obs):
    R = {(s, r["model"], r["ctx"], r["case"], r["seed"]): r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])}; pairs = [k[1:] for k in R if k[0] == "base" and ("head", *k[1:]) in R]
    out = ["| model | window | case | pairs | " + " | ".join(K) + " |", "|" + "---|" * (4 + len(K))]
    for key in dict.fromkeys(x for p in pairs for x in ((p[0], p[1], p[2]), (p[0], p[1], "all"), (p[0], "all", "all"))):
        g = [p for p in pairs if key[0] == p[0] and key[1] in (p[1], "all") and key[2] in (p[2], "all")]; t = lambda s, k: round(sum(R[(s, *p)][k] for p in g))
        out.append(f"| {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {len(g)} | " + " | ".join(f"{t('base', k)} -> {t('head', k)}" for k in K) + " |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
