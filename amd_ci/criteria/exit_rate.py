TITLE = "how often a finished pytest process does not exit, main against head"
MODE = "regression"
NEEDS = ["windows"]
def _r(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("runs were made", len(_r(obs)) >= 10, f"{len(_r(obs))} runs")]
def table(obs):
    t = ["| side | arm | runs | hung at exit | runs with a failed test |", "|---|---|---|---|---|"]
    for s in ("base", "head"):
        for arm in ("alone", "after another file"):
            v = [r for r in _r(obs) if r["side"] == s and r["arm"] == arm]
            t.append(f"| {s} | {arm} | {len(v)} | {sum(r['hung'] for r in v)} | {sum(bool(r['failed']) for r in v)} |")
    return "\n".join(t)
def head_is_worse(base, head):
    n = {s: sum(r["hung"] for r in _r({"head": head}) if r["side"] == s) for s in ("base", "head")}
    return n["head"] >= 3 and n["base"] == 0, f"hung at exit: main {n['base']}, head {n['head']}"
