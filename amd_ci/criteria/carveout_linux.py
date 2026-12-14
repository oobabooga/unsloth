"""Criteria (PR 19551, Linux gfx1151): with the shared-pool cap engaged, base caps at MemAvailable and drops the
unused carve-out; head adds exactly the carve-out credit it read from sysfs, still bounded by HIP free."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from carveout_common import cap_inputs, expected, states, table as _table  # noqa: E402

TITLE = "Linux APU carve-out credit in the GPU budget, base versus head"
MODE = "differential"
NEEDS = ["gpu"]


def gates(obs):
    out = []
    for n, o in states(obs).items():
        out.append((f"{n}: gfx1151 seen by torch", str(o.get("arch", "")).startswith("gfx1151"), str(o.get("arch"))))
        out.append((f"{n}: device is a shared-pool APU", bool(o.get("unified_ids")), str(o.get("unified_ids"))))
        c = cap_inputs(o.get("forced"))
        out.append((f"{n}: forced case measured", c is not None and c["pre_reserve"] is not None,
                    str(o.get("forced_skip") or o.get("backend_error") or c)))
        if c:
            out.append((f"{n}: cap engaged (HIP free > MemAvailable)", (c["hip_free"] or 0) > (c["avail"] or 0),
                        f"hip {c['hip_free']} avail {c['avail']}"))
    return out


def table(obs):
    return _table(obs)


def base_shows_defect(base):
    c = cap_inputs(base.get("forced"))
    amd = [s for s in base.get("sysfs", []) if s.get("vendor", "").lower() == "0x1002"]
    unused = (int(amd[0]["mem_info_vram_total"]) - int(amd[0]["mem_info_vram_used"])) // (1024 * 1024) if len(amd) == 1 else 0
    return bool(c and unused > 0 and c["pre_reserve"] == min(c["hip_free"], c["avail"]))


def head_is_fixed(head):
    c = cap_inputs(head.get("forced"))
    return bool(c and (c["linux_credit"] or 0) > 0 and c["pre_reserve"] == expected(c, True)
                and c["pre_reserve"] > min(c["hip_free"], c["avail"]))


def state_is_fixed(name, obs):
    return head_is_fixed(obs[name])
