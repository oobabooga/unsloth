"""Criteria: chats of several turns with thinking on, base versus head."""
TITLE = "Chats of three to five turns with thinking on, base versus head"
MODE = "regression"
NEEDS = ["gpu"]
K = ("right", "of", "secs", "slowest", "wrote", "read", "cuts", "silent", "errs")


def gates(obs):
    return [(f"{s} ran every chat to the end", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0 and not any("BUDGET" in x or "FATAL" in x for x in obs[s].get("setup", [])), str((obs.get(s) or {}).get("setup"))[:900]) for s in ("base", "head")]


def table(obs):
    R = {(s, r["model"], r["ctx"], r["case"], r["seed"]): r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])}
    pairs = [k[1:] for k in R if k[0] == "base" and ("head", *k[1:]) in R]
    out = ["| model | window | case | pairs | " + " | ".join(K) + " | ended by the test |", "|" + "---|" * (5 + len(K))]
    for key in dict.fromkeys((p[0], p[1], p[2]) for p in pairs):
        g = [p for p in pairs if p[:3] == key]; t = lambda s, k: round(sum(R[(s, *p)].get(k) or 0 for p in g))
        out.append(f"| {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {len(g)} | " + " | ".join(f"{t('base', k)} -> {t('head', k)}" for k in K) + f" | {t('base', 'timeout')} -> {t('head', 'timeout')} |")
    return "\n".join(out)


def head_is_worse(base, head):
    return False, "not judged here"
