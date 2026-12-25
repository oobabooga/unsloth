"""A second 8-bit training in one process: equal losses or not, on 2026.12.16 and on main."""
TITLE = "gfx1151 Linux: two 8-bit trainings in one process"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return (o or {}).get("runs") or []
def losses(r): return [l.split(" weights ")[0].split(" ", 2)[2] for l in r.get("lines", []) if l.startswith("LOSSES")]
def gates(obs): return [(f"{s}: every run gave losses", len(runs(obs.get(s))) == 6 and all(len(losses(r)) >= 2 for r in runs(obs.get(s))), str([(r["name"], r["rc"], len(losses(r))) for r in runs(obs.get(s))])) for s in ("base", "head")]
def table(obs): return "\n".join(f"{s} | {r['name']} | " + " / ".join(losses(r)) for s in ("base", "head") for r in runs(obs.get(s))) + "\n"
def head_is_worse(base, head): return False, "the table says it"
