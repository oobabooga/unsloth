"""Criteria: a diagnostic run, it only reports what the container did."""
TITLE = "Claude Desktop on a local model, documented steps"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu"]


def _head(obs):
    return next((v for k, v in obs.items() if not k.startswith("_") and k != "base"), {})


def gates(obs):
    rc = _head(obs).get("rc")
    return [("the container ran to its end", rc == 0, str(rc))]


def table(obs):
    h = _head(obs)
    return "\n".join(["| step |", "|---|"] + [f"| {x} |" for x in h.get("log", [])] + ["", ", ".join(h.get("pictures", []))])


def base_shows_defect(base):
    return True


def head_is_fixed(head):
    return head.get("rc") == 0 and bool(head.get("pictures"))
