#!/usr/bin/env python3
"""Pairs with probes/llama_staged_copy_probe.py."""
TITLE = "llama.cpp ROCm pinned copy and top-k, before and after the fixes"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def by(o):
    return {r["name"]: r for r in (o or {}).get("runs", [])}


def bad(o):
    out = []
    for n, r in by(o).items():
        # with every thread refused the direct copy is used, which the test's line on the switch reports
        ok = (r["failed"] == 0 and r["rc"] in (0, 1)) if n == "refuse_all" else r["rc"] == 0
        if not ok:
            out.append(f"{n} rc {r['rc']} failed {r['failed']}")
    return out


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s}: built and ran", "build_error" not in o and len(o.get("runs", [])) == 10, str(o.get("build_error") or len(o.get("runs", [])))[:1500]))
        r = by(o).get("staged_on") or {}
        out.append((f"{s}: the pinned copy really ran", bool(r.get("engaged")), str(r.get("engaged"))))
        out.append((f"{s}: direct copies pass", (by(o).get("staged_off") or {}).get("rc") == 0, str((by(o).get("staged_off") or {}).get("tail"))[:400]))
    return out


def table(obs):
    rows = ["| run | base | head |", "|---|---|---|"]
    b, h = by(obs.get("base")), by(obs.get("head"))
    c = lambda r: f"rc {r['rc']}, failed {r['failed']}, {r['tail'][-1][:110] if r['tail'] else ''}" if r else "-"
    return "\n".join(rows + [f"| {n} | {c(b.get(n))} | {c(h.get(n))} |" for n in (b or h)])


def base_shows_defect(o):
    x = bad(o)
    return bool(x), "; ".join(x) or "base passes everything"


def head_is_fixed(o):
    x = bad(o)
    return not x and len(by(o)) == 10, "; ".join(x) or "all runs pass"
