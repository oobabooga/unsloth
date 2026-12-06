"""Criteria (Windows): with RAM forced below HIP free, base ignores the unused carve-out, head credits it."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _carveout_common import RESERVE, dev0, gates, table  # noqa: E402,F401

TITLE = "Windows Strix Halo: unused BIOS carve-out counted above host RAM"
MODE = "differential"
NEEDS = ["gpu", "windows_rocm_wddm"]
TOL = 128


def base_shows_defect(base):
    d = dev0(base.get("forced"))
    credit = base.get("indep_carve_free_mib")
    return bool(d and credit and credit >= 64 and abs(d[1] - (base["forced_avail_mib"] - RESERVE)) <= 1)


def head_is_fixed(head):
    d = dev0(head.get("forced"))
    credit = head.get("indep_carve_free_mib")
    if not d or credit is None:
        return False
    want = min(head["hip_free_mib"], head["forced_avail_mib"] + credit) - RESERVE
    return d[1] > head["forced_avail_mib"] - RESERVE and abs(d[1] - want) <= TOL
