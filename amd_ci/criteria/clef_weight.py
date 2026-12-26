# SPDX-License-Identifier: AGPL-3.0-only
import math

MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu", "nvidia", "windows", "linux"]


def matches(row):
    return row["error"] < 3e-6 and row["weight_error"] < 1e-6


def gates(obs):
    checks = []
    for name in ("base", "head", "merge"):
        o = obs.get(name) or {}
        rows = [r for k in ("equal","mixed") for r in o.get(k,{}).get("rows",[])]
        ok = len(rows)==4 and all(r["gpu"] and math.isfinite(r["loss"]) and 0<r["update"]<1 for r in rows)
        checks.append((name+" ROCm steps",bool(ok and o.get("hip")), str(o.get("device"))))
        checks.append((name+" equal control",ok and all(map(matches,o["equal"]["rows"])),str(o.get("equal"))))
    return checks


def base_shows_defect(o):
    return any(r["error"]>1e-4 and r["weight_error"]>1e-5 for r in o["mixed"]["rows"])


def head_is_fixed(o):
    return all(map(matches,o["mixed"]["rows"]))


def table(obs):
    return "\n".join(f"{k} {v.get('mixed')}" for k,v in obs.items() if k in ("base","head","merge") and v)
