"""Informational: the numbers are the result."""
TITLE = "Windows commit per GiB of GPU memory"
MODE = "differential"
NEEDS = ["gpu"]
DIAGNOSTIC = True


def gates(obs):
    return [("both backends measured", all((v.get(k) or {}).get("rows") for n, v in obs.items() if not n.startswith("_") for k in ("hip", "vulkan")), "")]


def base_shows_defect(state):
    return True


def head_is_fixed(state):
    return True


def state_is_fixed(name, state):
    return True
