# SPDX-License-Identifier: AGPL-3.0-only
TITLE = "Image weights credited across GPU, CPU and GPU encoder placement (MiB)"
MODE = "differential"
NEEDS = ["gpu", "rocm"]

def gates(obs):
    return [(name, bool(o.get("gpu")) and len(o.get("measured", [])) == 3, str(o.get("measured")))
            for name, o in obs.items() if not name.startswith("_")]

def base_shows_defect(o):
    return o.get("measured") == [12, 12, 12]

def head_is_fixed(o):
    return o.get("measured") == [12, 8, 12] and o.get("placements") == [False, True, True] and o.get("flags") == [True,True] and o.get("fenced")==[True]*3

def table(obs):
    return "\n".join(f"{name}: {o.get('gpu')}, {o.get('measured')}, {o.get('placements')}, attention: {o.get('flags')}, fenced: {o.get('fenced')}" for name, o in obs.items() if not name.startswith("_"))
