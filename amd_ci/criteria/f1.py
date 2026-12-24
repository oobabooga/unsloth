"""Criteria: both arms finish; the recorded runs are compared after the download."""
TITLE = "Cut replies under a scripted server, base versus head"
MODE = "regression"
NEEDS = []


def gates(obs):
    return [(f"{s} ran to the end", bool((obs.get(s) or {}).get("lines")), str((obs.get(s) or {}).get("lines"))[:300]) for s in ("base", "head")]


def table(obs):
    return "\n\n".join(f"**{s}**\n\n```\n" + "\n".join((obs.get(s) or {}).get("lines", [])) + "\n```" for s in ("base", "head"))


def head_is_worse(base, head):
    return False, "compared after the download"
