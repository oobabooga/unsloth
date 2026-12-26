"""Criteria: a table of the programs, nothing is judged here."""
TITLE = "Studio and Mimir on the same tasks"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", (obs.get(s) or {}).get("rc") == 0 and len((obs.get(s) or {}).get("rows", [])) > 0, str((obs.get(s) or {}).get("setup"))[:900]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; out = ["| window | task | program | runs | right | seconds | compactions | refused | ended |", "|" + "---|" * 9]
    for k in dict.fromkeys((r["ctx"], r["task"], r["arm"]) for r in sorted(rows, key=lambda r: (r["ctx"], r["task"], r["arm"]))):
        g = [r for r in rows if (r["ctx"], r["task"], r["arm"]) == k]; t = lambda x: round(sum(r[x] for r in g)); out.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {t('right')} of {t('n')} | {t('secs')} | {t('comp')} | {t('refused')} | {sum(bool(r['why']) for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
