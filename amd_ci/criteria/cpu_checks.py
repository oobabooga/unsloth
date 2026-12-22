"""Criteria: model-free checks, base versus head: every suite passes on head, scripted traces and recorded runs finish."""
TITLE = "Model-free compaction checks, base versus head"
MODE = "regression"
NEEDS = []


def gates(obs):
    return [(f"{s} ran to the end", bool((obs.get(s) or {}).get("lines")), str((obs.get(s) or {}).get("lines"))[:300]) for s in ("base", "head")]


def table(obs):
    return "\n\n".join(f"**{s}** (rc {(obs.get(s) or {}).get('rc')}, {(obs.get(s) or {}).get('replay_rows')} replay rows)\n\n```\n" + "\n".join((obs.get(s) or {}).get("lines", [])) + "\n```" for s in ("base", "head"))


def _failed(o):
    return {x.split(" - ")[0] for x in (o or {}).get("lines", []) if x.startswith(("FAILED", "ERROR"))}


def head_is_worse(base, head):
    new = sorted(_failed(head) - _failed(base))
    return bool(new), f"failing only on head: {new[:10]}"
