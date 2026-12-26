"""Criteria: files read by a real model, arms of one tree."""
TITLE = "Questions about files, and small repairs"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [("every model ran", all(x.endswith("rc 0") or x.startswith("not run") for s in ("base", "head") for x in (obs.get(s) or {}).get("ran", [])) and bool((obs.get("head") or {}).get("rows")), str([(obs.get(s) or {}).get("ran") for s in ("base", "head")])[:600])]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; out = ["| model | window | kind | arm | runs | right | tokens written | calls | seconds |", "|" + "---|" * 9]
    for k in dict.fromkeys((r["model"], r["ctx"], r["code"] + 2 * r["plain"], r["arm"]) for r in rows):
        g = [r for r in rows if (r["model"], r["ctx"], r["code"] + 2 * r["plain"], r["arm"]) == k]; t = lambda x: round(sum(r.get(x) or 0 for r in g), 1)
        out.append(f"| {k[0].split('/')[-1]} | {k[1]} | {['documents', 'repair', 'no file'][k[2]]} | {k[3]} | {len(g)} | {t('right')}/{t('of')} | {t('wrote')} | {t('n')} | {t('secs')} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
