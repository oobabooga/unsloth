#!/usr/bin/env python3
"""One model with an automatic context on an AMD integrated GPU: its first launch must come up and answer."""
from __future__ import annotations
TITLE = "One model within the GPU memory Windows keeps resident"
MODE = "differential"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{n}: a server started", any(x.get("starts") for p in ((obs.get(n) or {}).get("pk") or {}).values() for x in p.get("rounds") or []), "") for n in ("base", "head")]


def base_shows_defect(o):
    return any((s.get("exit") or 0) != 0 for p in (o.get("pk") or {}).values() for x in p.get("rounds") or [] for s in x.get("starts") or [])


def head_is_fixed(o):
    return not base_shows_defect(o)
