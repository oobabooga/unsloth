"""Criteria: a day in the terminal interface with a real model, old program and new program."""
TITLE = "Terminal interface with a local model, thinking on"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} went through", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0, str((obs.get(s) or {}).get("setup"))[:900]) for s in ("base", "head")]


def table(obs):
    out = ["| state | step | s | ended |", "|---|---|---|---|"]
    for s, o in obs.items():
        for r in (o or {}).get("rows", []): out.append(f"| {s} | {r['step']} | {r['s']} | {r['ended']} |")
    return "\n".join(out)


def head_is_worse(base, head):
    return False, "read the screens"
