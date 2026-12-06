#!/usr/bin/env python3
"""Criteria: the installer routes a real gfx1151 host the same at base and head, and the
head's amdkfd VRAM reader parses this host's real sysfs topology."""

from __future__ import annotations

TITLE = "llama.cpp prebuilt route on a real Linux AMD host, base versus head"
MODE = "regression"
NEEDS: list[str] = []


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} routed", bool(o.get("routes")) and not o.get("error"), o.get("error") or "ok"))
        out.append((f"{name} saw ROCm on a gfx host", bool((o.get("host") or {}).get("has_rocm")), str(o.get("host"))))
    h = obs.get("head") or {}
    got = h.get("reader_widened_bytes")
    out.append(("head kfd reader parsed real sysfs (> 0 bytes)", isinstance(got, int) and got > 0, str(got)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | backend | routed ROCm | persist | rocm fallback |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        for b, r in ((obs.get(name) or {}).get("routes") or {}).items():
            rows.append(f"| {name} | {b} | {r['routed_has_rocm']} | {r['persist']} | {r['rocm_fallback']} |")
    h = obs.get("head") or {}
    rows.append("")
    rows.append(f"head: rdna4_prefer={h.get('rdna4_prefer')} reader_as_is={h.get('rdna4_reader_as_is')} "
                f"reader_widened={h.get('reader_widened_bytes')} kfd={h.get('kfd')}")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    b, h = base.get("routes") or {}, head.get("routes") or {}
    diff = [k for k in b if b.get(k) != h.get(k)]
    if diff:
        return True, "routes differ for: " + ", ".join(diff) + f" base={b} head={h}"
    return False, "every backend request routes identically"
