"""Criteria (PR 19551, Windows gfx1151): the Linux reader stays out of Windows and the budget formula is unchanged."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from carveout_common import cap_inputs, expected, states, table as _table  # noqa: E402

TITLE = "Windows APU GPU budget unchanged by the Linux carve-out credit"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    out = []
    for n, o in states(obs).items():
        out.append((f"{n}: gfx1151 seen by torch", str(o.get("arch", "")).startswith("gfx1151"), str(o.get("arch"))))
        c = cap_inputs(o.get("natural"))
        out.append((f"{n}: natural case measured", c is not None and c["final"] is not None,
                    str(o.get("backend_error") or c)))
    return out


def table(obs):
    return _table(obs)


def head_is_worse(base, head):
    bad = []
    for case in ("natural", "forced"):
        c = cap_inputs(head.get(case))
        if c is None:
            continue
        if c["linux_credit"] not in (None, []):
            bad.append(f"{case}: Linux reader returned {c['linux_credit']} on Windows")
        if c["pre_reserve"] is not None and c["pre_reserve"] != expected(c, False):
            bad.append(f"{case}: cap {c['pre_reserve']} != base formula {expected(c, False)}")
    if bad:
        return True, "; ".join(bad)
    return False, "head budget follows the base formula on Windows; Linux reader inert"
