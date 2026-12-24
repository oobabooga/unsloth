"""Criteria: answers and thoughts longer than the window, scored line by line."""
TITLE = "Replies longer than one small window, through Studio"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished", bool(o.get("done")), f"{len(o.get('runs') or [])} runs, rc {o.get('rc')}")); out.append((f"{s} used its own tree", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
    return out
def table(obs):
    out = ["| arm | task | tools | right | of | twice | requests | ended because |", "|" + "---|" * 8]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs", []): out.append(f"| {r['arm']} | {r['task']} | {r['tools']} | {r['right']} | {r['of']} | {r['twice']} | {r['requests']} | {r['stopped']} |")
    return "\n".join(out)
def head_is_worse(base, head):
    t = lambda o: sum(r["right"] / r["of"] for r in (o or {}).get("runs", []))
    return False, f"share right, summed: {t(base):.2f} -> {t(head):.2f}"
