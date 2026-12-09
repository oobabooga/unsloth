#!/usr/bin/env python3
"""Criteria for probes/pcache_probe.py: #22307 persists the ROCm regional compile, SDPA children and RDNA W8A8
parity load probes across processes (merged e26b37f913 vs its parent).

Defect (base = parent): a probe that ran in process 1 runs again in process 2 (same Studio home).
Fixed (head = merge commit): every probe that ran in process 1 is answered from the cache in process 2 (0 real runs,
a cache-hit log line), process 2's load drop beyond the base's own P1 -> P2 drop is at least half the probe seconds
process 1 spent, and the two renders are pixel-identical. On a re-run, the namespace fingerprint fields that differ
between the processes are named.
"""

from __future__ import annotations

TITLE = "gfx1151: #22307 ROCm load probes persisted across Studio processes (int8 load + render, exclusive GPU)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "multi_gpu", "windows"]
PROBES = ("compile", "sdpa_children", "w8a8_parity")
_KEEP: dict = {}


def _arm(st: dict, tag: str) -> dict:
    return (st.get("arms") or {}).get(tag) or {}


def _ok(rec: dict) -> bool:
    return rec.get("verdict") == "ok" and rec.get("rc") == 0 and bool(rec.get("pixel_sha256"))


def _runs(rec: dict, p: str) -> int:
    return int(((rec.get("probes") or {}).get(p) or {}).get("runs") or 0)


def _secs(rec: dict) -> float:
    return sum(float(((rec.get("probes") or {}).get(p) or {}).get("seconds") or 0) for p in PROBES)


def _ran(rec: dict) -> list:
    return [p for p in PROBES if _runs(rec, p) > 0]


def _drop(st: dict):
    p1, p2 = _arm(st, "P1"), _arm(st, "P2")
    return (p1["load_s"] - p2["load_s"]) if _ok(p1) and _ok(p2) else None


def _fp_diff(st: dict, p: str) -> str:
    f1 = ((_arm(st, "P1").get("fingerprints") or {}).get(p)) or {}
    f2 = ((_arm(st, "P2").get("fingerprints") or {}).get(p)) or {}
    out = []
    for card in sorted(set(f1) | set(f2)):
        a, b = (f1.get(card) or {}).get("fingerprint") or {}, (f2.get(card) or {}).get("fingerprint") or {}
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        out.append(f"{card}: " + (", ".join(f"{k} {str(a.get(k))[:80]} -> {str(b.get(k))[:80]}" for k in diff)
                                  if diff else "fingerprint identical"))
    return "; ".join(out) or "no fingerprint recorded"


def gates(obs: dict) -> list:
    base, head = obs.get("base") or {}, obs.get("head") or {}
    _KEEP["base"], _KEEP["head"] = base, head
    out = []
    for name, st in (("base", base), ("head", head)):
        out.append((f"{name}: P1 and P2 loaded and rendered", all(_ok(_arm(st, t)) for t in ("P1", "P2")),
                    "; ".join(f"{t}: {_arm(st, t).get('verdict')} rc {_arm(st, t).get('rc')} "
                              f"{str(_arm(st, t).get('error'))[:200]}" for t in ("P1", "P2"))))
        out.append((f"{name}: own tree imported", all(_arm(st, t).get("own_tree") for t in ("P1", "P2")), ""))
    out.append(("gfx1151", "gfx1151" in str(_arm(head, "P1").get("arch")), str(_arm(head, "P1").get("arch"))))
    out.append(("cache module at head only", _arm(head, "P1").get("has_cache_module") is True
                and _arm(base, "P1").get("has_cache_module") is False, ""))
    out.append(("head P1 ran at least one of the three probes", bool(_ran(_arm(head, "P1"))),
                f"ran {_ran(_arm(head, 'P1'))}; base P1 ran {_ran(_arm(base, 'P1'))}"))
    return out


def base_shows_defect(base: dict) -> bool:
    p1, p2 = _arm(base, "P1"), _arm(base, "P2")
    return any(_runs(p2, p) > 0 for p in _ran(p1))


def head_is_fixed(head: dict) -> tuple:
    base = _KEEP.get("base") or {}
    p1, p2 = _arm(head, "P1"), _arm(head, "P2")
    rerun = [p for p in _ran(p1) if _runs(p2, p) > 0]
    if rerun:
        return False, "process 2 re-ran " + "; ".join(f"{p} (key change: {_fp_diff(head, p)})" for p in rerun)
    logged = [p for p in _ran(p1) if p != "w8a8_parity"]  # the parity probe logs no line on a hit
    if len(p2.get("hit_lines") or []) < len(logged):
        return False, f"process 2 logged {len(p2.get('hit_lines') or [])} cache-hit lines for {logged}"
    if p1.get("pixel_sha256") != p2.get("pixel_sha256"):
        return False, f"renders differ (max abs {head.get('p1_p2_max_abs')})"
    hd, bd, ps = _drop(head), _drop(base), _secs(p1)
    if hd is None or bd is None:
        return False, "load times missing"
    if hd - bd < 0.5 * ps:
        return False, (f"load drop {hd:.1f} s (base drop {bd:.1f} s) is short of the probe time {ps:.1f} s")
    return True, f"probes {_ran(p1)} answered from the cache; drop {hd:.1f} s vs base {bd:.1f} s, probe time {ps:.1f} s"


def _f(x, nd = 1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table(obs: dict) -> str:
    L = ["| state | proc | load s | compile runs/s | sdpa children runs/s | w8a8 parity runs/s | cache-hit lines | "
         "render s | pixel sha256 | page cache MiB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        st = obs.get(name) or {}
        for t, r in (st.get("arms") or {}).items():
            pr = r.get("probes") or {}
            cells = " | ".join(f"{(pr.get(p) or {}).get('runs', '-')} / {(pr.get(p) or {}).get('seconds', '-')}"
                               for p in PROBES)
            d = r.get("drop") or {}
            L.append(f"| {name} | {t} | {_f(r.get('load_s'))} | {cells} | {len(r.get('hit_lines') or [])} | "
                     f"{_f(r.get('render_s'), 2)} | {str(r.get('pixel_sha256'))[:16]} | "
                     f"{d.get('cached_before_mib')} -> {d.get('cached_after_mib')} |")
    L.append("")
    for name in ("base", "head"):
        st = obs.get(name) or {}
        L.append(f"- {name}: P1-P2 load drop {_f(_drop(st))} s; P1 probe seconds {_f(_secs(_arm(st, 'P1')))}; "
                 f"P1/P2 max abs pixel {st.get('p1_p2_max_abs')}; status {_arm(st, 'P1').get('status')}")
        for t in ("P1", "P2"):
            r = _arm(st, t)
            for line in (r.get("hit_lines") or [])[:4]:
                L.append(f"  - {name} {t} hit: {line[:300]}")
            for line in (r.get("probe_lines") or [])[:6]:
                L.append(f"  - {name} {t} probe: {line[:300]}")
            if r.get("verdict") != "ok":
                L.append(f"  - {name} {t} FAILED rc {r.get('rc')}: {str(r.get('error'))[:500]}")
    head = obs.get("head") or {}
    for p in PROBES:
        L.append(f"- head fingerprint {p} P1 vs P2: {_fp_diff(head, p)}")
    return "\n".join(L)
