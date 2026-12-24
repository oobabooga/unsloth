"""Criteria: whole suites, base versus head: nothing fails twice on head alone."""
TITLE = "Test suites, base versus head"
MODE = "regression"
NEEDS = []
def gates(obs):
    return [(f"{s} ran", bool((obs.get(s) or {}).get("tests") or (obs.get(s) or {}).get("frontend")), str((obs.get(s) or {}).get("outcomes"))[:300]) for s in ("base", "head")]
def table(obs):
    return "\n\n".join(f"**{s}**: {(obs.get(s) or {}).get('files')} files, {(obs.get(s) or {}).get('outcomes')}, frontend {(obs.get(s) or {}).get('frontend')}" for s in ("base", "head"))
def head_is_worse(base, head):
    new = sorted(set((head or {}).get("red_twice", [])) - set((base or {}).get("red_twice", [])))
    return bool(new), f"red twice only on head: {new[:10]}"
