#!/usr/bin/env python3
"""One model with an automatic context on an AMD integrated GPU: its first launch must come up and answer."""
from __future__ import annotations
TITLE = "One model within the GPU memory Windows keeps resident"
MODE = "differential"
NEEDS = ["gpu", "windows_rocm_wddm"]


def _clean(o):
    r = o.get("rounds") or []
    return len(r) == 2 and all(x.get("ok") and x.get("tok_s") for x in r) and [len(x.get("starts") or []) for x in r] == [2, 1]


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}; r = o.get("rounds") or []
        out.append((f"{n}: every round started a llama-server", bool(r) and all(x.get("starts") for x in r), str(o.get("error") or o.get("exit"))))
    return out


def base_shows_defect(o):
    return any((s.get("exit") or 0) != 0 for x in o.get("rounds") or [] for s in (x.get("starts") or [])[:1])


def head_is_fixed(o):
    return _clean(o)
