"""Criteria: long chats and long tool runs on a real model, base versus head."""
TITLE = "Long chats and long tool runs"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")] + [(f"{s} really cut", sum(r["turns_cut"] for r in (obs.get(s) or {}).get("rows", [])) > 0, "") for s in ("base", "head")]
def table(obs):
    out = ["| state | model | window | case | runs | right | near | far | turns with a cut | big reads | read | cached | read s | run s | questions right | questions after a cut turn | read at their first request |", "|" + "---|" * 17]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows", [])
        for key in dict.fromkeys((r["model"], r["ctx"], r["case"]) for r in rows):
            g = [r for r in rows if (r["model"], r["ctx"], r["case"]) == key]; t = lambda k: round(sum(r[k] for r in g), 1)
            out.append(f"| {s} | {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {len(g)} | {t('right')}/{t('of')} | {t('near')}/{t('near_of')} | {t('far')}/{t('far_of')} | {t('turns_cut')} | {t('big_reads')} | {t('read')} | {t('cached')} | {t('read_s')} | {t('secs')} | {sum(r.get('asked_right', 0) for r in g)}/{sum(r.get('asked', 0) for r in g)} | {sum(r.get('after_n', 0) for r in g)} | {sum(r.get('after', 0) for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
