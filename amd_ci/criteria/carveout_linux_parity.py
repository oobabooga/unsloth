"""Criteria (Linux): the PR must leave ROCm APU sizing unchanged; its reader answers None off Windows."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _carveout_common import RESERVE, dev0, gates, table  # noqa: E402,F401

TITLE = "Linux Strix Halo: APU sizing unchanged"
MODE = "regression"
NEEDS = ["gpu"]


def head_is_worse(base, head):
    bad = []
    for n, s in (("base", base), ("head", head)):
        d = dev0(s.get("forced"))
        if not d or d[1] != s["forced_avail_mib"] - RESERVE or d[2] != 0:
            bad.append(f"{n} forced {d} != ({s['forced_avail_mib'] - RESERVE}, total 0)")
    if head.get("has_pr_reader") and head.get("pr_reader_first") is not None:
        bad.append(f"head reader returned {head.get('pr_reader_first')} on Linux")
    bn, hn = dev0(base.get("natural")), dev0(head.get("natural"))
    if not bn or not hn or bn[2] != hn[2] or abs(bn[1] - hn[1]) > 1024:
        bad.append(f"natural differs: base {bn} head {hn}")
    if bad:
        return True, "; ".join(bad)
    return False, f"forced and natural sizing identical in shape; natural base {bn} head {hn}"
