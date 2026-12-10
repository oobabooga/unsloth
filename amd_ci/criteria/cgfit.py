#!/usr/bin/env python3
"""Criteria (diagnostic): a cgroup memory cap below FLUX.2 klein 4B's need on gfx1151. Base: the load is not refused
(OOM-killed, crashes, or loads); head: refused with the unified-memory shortfall message. Uncapped: both render, and
the 512 px render is pixel-identical base vs head. Reports what it saw; the run is DIAGNOSTIC."""
from __future__ import annotations

TITLE = "gfx1151: FLUX.2 klein 4B under a cgroup memory cap (base vs head) + uncapped render parity"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia", "xpu", "mlx", "windows", "discrete_gpu"]


def _st(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _sha(v):
    r = (v.get("uncapped") or {}).get("result") or []
    return r[0].get("pixel_sha256") if r else None


def gates(obs):
    st = _st(obs)
    return [("both states rendered uncapped", all(_sha(v) for v in st.values()),
             ", ".join(f"{k}={_sha(v)}" for k, v in st.items()))]


def table(obs):
    rows = ["| state | cap method | uncapped rc | pixel sha256 | capped rc | capped ready | shortfall refusal |",
            "|---|---|---|---|---|---|---|"]
    for n, v in _st(obs).items():
        c = v.get("capped") or {}
        rows.append(f"| {n} | {v.get('cap_method')} | {(v.get('uncapped') or {}).get('rc')} | {_sha(v)} | {c.get('rc')} | "
                    f"{bool(c.get('ready'))} | {c.get('shortfall_error_seen')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    c = base.get("capped")
    return bool(c) and not c.get("shortfall_error_seen")


def head_is_fixed(head):
    c = head.get("capped")
    return bool(c) and bool(c.get("shortfall_error_seen")) and c.get("rc") not in (-9, 137)
