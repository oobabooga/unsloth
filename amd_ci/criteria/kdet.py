#!/usr/bin/env python3
"""Criteria for probes/kdet_probe.py: FLUX.3 Klein Auto seeded replay on gfx1151 Linux.

Defect (base): the 256-token ROCm flash bucket (Klein's text-only blocks) is decided by a timing race in every fresh
process, and its outcome moves the pixels (forced flash vs forced native render different images).
Fixed (head): that bucket is decided without timing in every process, and every render of every process (fresh and
returning) is the same image."""
from __future__ import annotations

import statistics

TITLE = "gfx1151: FLUX.3 Klein Auto seeded replay (256-token ROCm flash bucket)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]
NATURAL = ("n1", "n2", "n3", "w1")


def _arms(state):
    return {a["arm"]: a for a in ((state or {}).get("arms") or []) if a.get("verdict") == "ok"}


def _images(a):
    return [(r.get("image") or [None])[0] for r in a.get("renders") or []]


def _v256(a):
    for _, msg in a.get("log") or []:
        if "256 query x 256 key" in msg and "untimed" in msg:
            return "untimed-native"
        if "flash block" in msg and "256 tokens" in msg:
            return ("timed-" + msg.rsplit("-> ", 1)[-1].strip()) + (" (cached)" if " cached " in msg else "")
    return "none"


def base_shows_defect(base):
    arms = _arms(base)
    if not all(k in arms for k in ("fflash", "fnative", "n1", "n2", "n3")):
        return False, "missing base arms"
    f, n = _images(arms["fflash"]), _images(arms["fnative"])
    raced = all(_v256(arms[k]).startswith("timed-") and "cached" not in _v256(arms[k]) for k in ("n1", "n2", "n3"))
    moved = bool(f and n and f[0] and n[0] and f[0] != n[0])
    return raced and moved, f"256 bucket timed per fresh process: {raced}; forced flash vs native image differ: {moved}"


def head_is_fixed(head):
    arms = _arms(head)
    if not all(k in arms for k in NATURAL):
        return False, "missing head arms"
    imgs = {i for k in NATURAL for i in _images(arms[k])}
    untimed = all(_v256(arms[k]) == "untimed-native" for k in NATURAL)
    return untimed and len(imgs) == 1 and None not in imgs, \
        f"256 bucket untimed native in every process: {untimed}; distinct images over all renders: {len(imgs)}"


def gates(obs):
    b, h = _arms(obs.get("base")), _arms(obs.get("head"))
    want_b = {x for x in str((obs.get("base") or {}).get("requested_arms") or "").split(",") if x} - {"prefetch"}
    want_h = {x for x in str((obs.get("head") or {}).get("requested_arms") or "").split(",") if x} - {"prefetch"}
    return [("every base arm ok", bool(want_b) and set(b) >= want_b, f"{sorted(b)} vs {sorted(want_b)}"),
            ("every head arm ok", bool(want_h) and set(h) >= want_h, f"{sorted(h)} vs {sorted(want_h)}"),
            ("on the GPU", all(a.get("device") for a in list(b.values()) + list(h.values())),
             str({a.get("device") for a in list(b.values()) + list(h.values())})),
            ("DiT hooks fired", all(r.get("dit") for a in list(b.values()) + list(h.values())
                                    for r in a.get("renders") or []), "every render hashed DiT calls"),
            ("head runs the head tree", all(a.get("has_share_rule") for a in h.values())
             and not any(a.get("has_share_rule") for a in b.values()), "share rule present only on head")]


def _first_diff(a, ref):
    """First DiT call (index, field) where render r0 of arm a differs from r0 of ref."""
    ra, rr = (a.get("renders") or [{}])[0].get("dit") or [], (ref.get("renders") or [{}])[0].get("dit") or []
    for i, (x, y) in enumerate(zip(ra, rr)):
        for k in ("in", "txt", "t", "out"):
            if x.get(k) != y.get(k):
                return f"call {i} {k}"
    return "none" if len(ra) == len(rr) else f"call count {len(ra)} vs {len(rr)}"


def table(obs):
    L = ["| state | arm | 256 bucket | load s | render walls s | images | first DiT diff vs base n1 | vae |",
         "|---|---|---|---|---|---|---|---|"]
    ref = _arms(obs.get("base")).get("n1") or {}
    speed = {}
    for st in ("base", "head"):
        for k, a in _arms(obs.get(st)).items():
            rs = a.get("renders") or []
            if not rs:
                continue
            walls = [r.get("wall_s") for r in rs]
            vae = sorted({v for r in rs for v in (r.get("vae") or [])})
            L.append(f"| {st} | {k} | {_v256(a)} | {a.get('load_s')} | {walls} | {_images(a)} | "
                     f"{_first_diff(a, ref) if ref else '-'} | {vae[:3]} |")
            if k in ("n1", "n2", "n3") and len(walls) >= 2:
                speed.setdefault(st, []).append((walls[0], statistics.median(walls[1:])))
    L += ["", "| state | first image s per process | steady s/image per process (median r1-r3) |", "|---|---|---|"]
    for st, v in speed.items():
        L.append(f"| {st} | {[x[0] for x in v]} | {[round(x[1], 3) for x in v]} |")
    return "\n".join(L)
