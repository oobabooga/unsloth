#!/usr/bin/env python3
"""Criteria: ROCm resident-copy staging (diffusion_memory._resident_device_copy), base vs head on gfx1151.
Diagnostic no-regression: both states load and render; head renders the same pixels as base; engagement
counts reported (keep_groups_resident calls, resident copies, clone-path copies)."""
from __future__ import annotations

TITLE = "Studio diffusion load + renders, _resident_device_copy engagement, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
DIAGNOSTIC = True


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _ok(o: dict) -> bool:
    r = o.get("renders") or []
    return "load_s" in o and len(r) >= 2 and all("sha" in x for x in r)


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    return [
        ("gfx1151 ROCm torch in every state", all(str(v.get("arch", "")).startswith("gfx1151") and v.get("hip")
                                                for v in st.values()),
         ", ".join(f"{k}={v.get('arch')}/{v.get('hip')}" for k, v in st.items())),
        ("every state loaded and rendered 2 images", all(_ok(v) for v in st.values()),
         ", ".join(f"{k}={v.get('load_error') or v.get('driver_error') or [x.get('error') for x in v.get('renders') or []]}"
                   for k, v in st.items())),
        ("head carries _resident_device_copy, base does not",
         st.get("head", {}).get("has_resident_device_copy") is True
         and st.get("base", {}).get("has_resident_device_copy") is False, ""),
    ]


def table(obs: dict) -> str:
    rows = ["| state | integrated | mem kind | load s | s/img | keep calls | resident copies | clones | sha (r0, r1) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        e = v.get("eng") or {}
        mr = v.get("memory_reading")
        kind = mr[2] if isinstance(mr, list) and len(mr) > 2 else mr
        shas = ", ".join(str(x.get("sha", x.get("error")))[:16] for x in v.get("renders") or [])
        rows.append(f"| {n} | {v.get('is_integrated')} | {kind} | {v.get('load_s')} | {v.get('s_per_img')} | "
                    f"{e.get('keep_calls')} | {e.get('resident_copies')} | {e.get('clones')} | {shas} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    if not _ok(head):
        return True, "head did not load/render"
    b = [x.get("sha") for x in base.get("renders") or []]
    h = [x.get("sha") for x in head.get("renders") or []]
    if b != h:
        return True, f"images differ: base {b} head {h}"
    return False, "images identical"
