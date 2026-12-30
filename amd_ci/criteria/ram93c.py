"""Issue 28293: RAM and commit of a launch with page-locked experts on Windows with HIP. Diagnostic: numbers only."""
TITLE = "Page-locked experts against a mapped file on Windows with HIP: RAM and commit while loading and in long prompts"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "windows", "discrete_gpu"]


def _ok(s):
    return len(s.get("runs") or []) == 2 and all(r.get("load_s") and len(r.get("reqs") or []) == 6 for r in s["runs"])


def gates(obs):
    states = {k: v for k, v in obs.items() if not k.startswith("_")}
    return [("both launches ran to the end in every state", all(_ok(s) for s in states.values()), "")]


def base_shows_defect(s):
    return True, "numbers only"


def head_is_fixed(s):
    return _ok(s), "numbers only"


def state_is_fixed(name, s):
    return head_is_fixed(s)
