"""A test of testq.py that must pass on both trees: worse = it passes at the base and fails at the head. A test that fails at the base too answers nothing (a gate, so INCONCLUSIVE)."""
TITLE = "testq.py: one test, base against head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
ran = lambda o: isinstance((o or {}).get("rc"), int)  # noqa: E731


def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("%s: torch sees an AMD GPU" % n, "gfx" in str(o.get("gpu")), str(o.get("gpu"))) for n, o in (("base", b), ("head", h))] + [("the test passes at the base", b.get("rc") == 0, "rc %s" % b.get("rc"))]


def table(obs):
    return "\n".join(["| state | exit code | minutes | GPU |", "|---|---|---|---|"] + ["| %s | %s | %s | %s |" % (n, o.get("rc"), o.get("minutes"), o.get("gpu")) for n, o in obs.items() if not n.startswith("_") and o])


def head_is_worse(base, head):
    return head.get("rc") != 0, "exit code at the head: %s" % head.get("rc")
