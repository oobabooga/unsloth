"""Criteria: does an answer cut inside a closing tag go on where it stopped. Descriptive: the two states are two models."""
TITLE = "An answer cut inside a closing tag"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | thinking | cut | right | of |", "|" + "---|" * 5]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", [])
        for arm in ("plain", "think"):
            for kind in ("token", "inside", "control"):
                rs = [r for r in rows if r["arm"] == arm and r["kind"] == kind]
                if rs: out.append(f"| {rs[0]['model']} | {arm} | {kind} | {sum(r['ok'] for r in rs)} | {len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
