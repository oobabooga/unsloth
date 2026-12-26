"""A test of testq.py that must fail at the base and pass at the head (add --base-fails)."""
from pathlib import Path

exec(compile((Path(__file__).resolve().parent / "testq_same.py").read_text(encoding="utf-8"), "testq_same.py", "exec"))
MODE = "differential"
_all = gates


def gates(obs):
    return _all(obs)[:2] + [("the test ran at the base", ran(obs.get("base")), "")]


def base_shows_defect(base):
    return base.get("rc") not in (0, 124)


def head_is_fixed(head):
    return head.get("rc") == 0
