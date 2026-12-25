"""Criteria: small tasks right, old build against new build."""
TITLE = "Small coding and look-up tasks, old build against new build"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", (obs.get(s) or {}).get("rc") == 0 and len((obs.get(s) or {}).get("rows", [])) > 0, "") for s in ("base", "head")]
def table(obs):
    out = ["| state | right | seconds | requests | calls | failed calls | empty replies | cut |", "|" + "---|" * 8]
    for s in ("base", "head"): r = obs[s]["rows"]; out.append(f"| {s} | {sum(x['ok'] for x in r)} of {len(r)} | {sum(x['s'] for x in r):.0f} | {sum(x['requests'] for x in r)} | {sum(x['calls'] for x in r)} | {sum(sum(x['failed'].values()) for x in r)} | {sum(x['empty'] for x in r)} | {sum(x['cut'] for x in r)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
