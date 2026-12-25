"""Criteria: the matrix is there. It is read by hand."""
TITLE = "One-line faults and the tests that notice them"
MODE = "regression"
NEEDS = []


def gates(obs):
    return [("matrix written", (obs.get("head") or {}).get("rc") == 0, str((obs.get("head") or {}).get("said"))[-400:])]


def table(obs):
    return str((obs.get("head") or {}).get("said"))[-1500:]


def head_is_worse(base, head):
    return False, "read by hand"
