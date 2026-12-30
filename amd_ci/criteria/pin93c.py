"""Issue 28293: RAM and commit of a launch with page-locked experts on Windows with HIP. Diagnostic: numbers only."""
TITLE = "Page-locked host memory that HIP gives on Windows"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "windows", "discrete_gpu"]


def _ok(s):
    return bool(((s.get("flags") or {}).get("0") or {}).get("stop"))


def gates(obs):
    states = {k: v for k, v in obs.items() if not k.startswith("_")}
    return [("both launches ran to the end in every state", all(_ok(s) for s in states.values()), "")]


def base_shows_defect(s):
    return True, "numbers only"


def head_is_fixed(s):
    return _ok(s), "numbers only"


def state_is_fixed(name, s):
    return head_is_fixed(s)
