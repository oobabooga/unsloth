"""Criteria: how long a call may hold the reply, and one line under a killed program."""
TITLE = "Time until a call goes on in the background"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:300]) for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", [])]; out = ["| window | kind | task | arm | n | right | made up | second start | real seconds, median | same killed call again |", "|" + "---|" * 10]
    for k in dict.fromkeys((r["ctx"], r["kind"], r["task"], r["arm"]) for r in sorted(rows, key=lambda r: (r["ctx"], r["kind"], r["task"], r["arm"]))):
        g = [r for r in rows if (r["ctx"], r["kind"], r["task"], r["arm"]) == k]; out.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(g)} | {sum(r['right'] for r in g)} | {sum(r.get('made_up', False) for r in g)} | {sum(r.get('starts', 1) > 1 for r in g)} | {sorted(r['real_s'] for r in g)[len(g) // 2]} | {sum(r['same_again'] for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
