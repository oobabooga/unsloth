#!/usr/bin/env python3
"""GPU memory in use on an AMD integrated GPU, when Get-Counter knows no English counter name."""
from __future__ import annotations
TITLE = "GPU memory in use on a Windows in another language"
MODE = "differential"
NEEDS = ["gpu"]


def _cap(o, tag, arm):
    return ((o.get(tag) or {}).get(arm) or {}).get("cap_free_mib")


def gates(obs):
    return [(f"{n}: server ran and the English names read about 15 GiB or more", bool(o.get("server_alive")) and (_cap(o, "empty", "english") or 0) - (_cap(o, "loaded", "english") or 10**9) >= 15000, str(o.get("error") or "")) for n in ("base", "head") for o in [obs.get(n) or {}]]


def base_shows_defect(o):
    return _cap(o, "loaded", "other_language") is None


def head_is_fixed(o):
    a, b = _cap(o, "loaded", "other_language"), _cap(o, "loaded", "english")
    return a is not None and b is not None and abs(a - b) <= 512
