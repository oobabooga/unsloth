"""Criteria: long files written in a small window, scored by hidden checks. Descriptive."""
TITLE = "A module too long for one small window, written by a real model and scored by hidden checks"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; runs = o.get("runs") or []
        out.append((f"{s} finished its runs", o.get("skipped") or bool(runs), f"{len(runs)} runs"))
        out.append((f"{s} used this checkout", o.get("skipped") or any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
    return out
def table(obs):
    lines = ["| arm | ctx | task | seed | right of 14 | there | requests | seconds | ended because | wrong or error |", "|" + "---|" * 10]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs", []):
            q = r.get("score") or {}; lines.append(f"| {r['arm']} | {r['effective']} | {r['task']} | {r['seed']} | {q.get('right')} | {q.get('there')} | {r['requests']} | {r['secs']} | {r['stopped']} | {q.get('error') or ', '.join(q.get('wrong', []))} |")
    return "\n".join(lines)
def head_is_worse(base, head):
    mean = lambda o: sum((r.get("score") or {}).get("right", 0) for r in (o or {}).get("runs", [])) / max(1, len((o or {}).get("runs", [])))
    return False, f"functions right: {mean(base):.2f} -> {mean(head):.2f}"
