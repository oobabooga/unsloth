"""Criteria: bug fixing over a Custom connection, the model's own thoughts sent back or not. Scores are descriptive, engagement is a gate."""
TITLE = "Bug fixing over a Custom connection to a llama-server: main against the branch, same seeds"
MODE = "regression"
NEEDS = ["gpu"]
def _sum(o, k): return sum(r.get(k) or 0 for r in (o or {}).get("runs", []))
def _right(r): return (r.get("score") or {}).get("right", 0)
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; runs = o.get("runs") or []; f, c = _sum(o, "followups"), _sum(o, "carrying")
        out.append((f"{s} finished its runs", bool(runs), f"{len(runs)} runs"))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), str(o.get("setup"))[:300]))
        out.append((f"{s}: follow-up requests that carry a thought", f > 0 and (c == 0 if s == "base" else c > 0), f"{c} of {f}"))
    return out
def table(obs):
    lines = ["| arm | task | seed | right of 14 | calls | output tokens | seconds | peak prompt | follow-ups | carrying a thought | ended | error |", "|" + "---|" * 12]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs", []): lines.append(f"| {r['arm']} | {r['task']} | {r['seed']} | {_right(r)} | {r['calls']} | {r['output']} | {r['secs']} | {r['peak_prompt']} | {r['followups']} | {r['carrying']} | {r['stopped']} | {'; '.join(r['errors'])[:120]} |")
    return "\n".join(lines)
def head_is_worse(base, head):
    key = lambda r: (r["task"], r["seed"]); b = {key(r): _right(r) for r in (base or {}).get("runs", [])}; h = {key(r): _right(r) for r in (head or {}).get("runs", [])}; both = b.keys() & h.keys()
    return False, f"right {sum(b[k] for k in both)} -> {sum(h[k] for k in both)} of {14 * len(both)}; better {sum(h[k] > b[k] for k in both)}, worse {sum(h[k] < b[k] for k in both)}, same {sum(h[k] == b[k] for k in both)}"
