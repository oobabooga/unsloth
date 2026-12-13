#!/usr/bin/env python3
"""Criteria for probes/adam_hip_2gib_probe.py: on gfx1151 a 2 GiB+ tensor stepped after a small one must be
updated uniformly. Base shows the defect when any element differs; head is fixed when none do."""

from __future__ import annotations

TITLE = "Adam per weight launch: 2 GiB+ tensor after a small one (HIP 32-bit buffer specialization)"
MODE = "differential"
NEEDS = ["gpu", "nvidia"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _bad(o, case):
    r = o.get(case) or {}
    if "error" in r or not r:
        return None
    if case == "adam32":
        return r["s1_differ"] + r["s2_differ"] + r["p_differ"]
    return r["p_differ"] + r["p_unchanged"]


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: ROCm torch", bool(o.get("hip")), str(o.get("hip"))))
        out.append((f"{name}: GPU visible", bool(o.get("gpu")), str(o.get("arch"))))
        out.append((f"{name}: no probe error", "error" not in o, str(o.get("error"))[:200]))
        r = o.get("adam32") or {}
        out.append((f"{name}: adam32 ran", "error" not in r and bool(r), str(r.get("error"))[:200]))
        out.append((f"{name}: adam32 moments over 2 GiB", (r.get("moment_bytes") or 0) >= 2 ** 31,
                    str(r.get("moment_bytes"))))
        out.append((f"{name}: small weight stepped", (r.get("small_p0") or 0.5) != 0.5, str(r.get("small_p0"))))
    return out


def table(obs):
    rows = ["| state | adam32 elements differing (s1+s2+p) | adam32 launchers added | adam8 weight elements wrong "
            "(differ+unchanged) | adam8 launchers added |", "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        a, b = o.get("adam32") or {}, o.get("adam8") or {}
        rows.append(f"| {name} | {_bad(o, 'adam32')} | {a.get('launchers_added')} | "
                    f"{_bad(o, 'adam8') if 'error' not in b else 'error: ' + b['error'][:60]} | {b.get('launchers_added')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    bad = _bad(base, "adam32")
    return bool(bad), f"adam32 base: {bad} elements differ; adam8 base: {_bad(base, 'adam8')}"


def head_is_fixed(head):
    a, b = _bad(head, "adam32"), _bad(head, "adam8")
    ok = a == 0 and b in (0, None)
    return ok, f"adam32 head: {a} elements differ; adam8 head: {b}"
