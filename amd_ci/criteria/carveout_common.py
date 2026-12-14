"""Shared judging for the PR 19551 carve-out probe."""
from __future__ import annotations


def states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def first(x):
    return x[0] if x else None


def cap_inputs(m):
    """(hip_free, avail, win_credit, linux_credit, pre_reserve_raw, final_free) the backend used."""
    if not m or m.get("error"):
        return None
    hip = first(m.get("hip"))
    shared = [r for r in m.get("reserve_in", []) if r[1]]
    return {
        "hip_free": hip[0] if hip else None,
        "avail": first(m.get("avail")),
        "win_credit": first(m.get("win_credit")),
        "linux_credit": first(m.get("linux_credit")),
        "pre_reserve": shared[0][0] if shared else None,
        "final": first(m.get("result"))[1] if m.get("result") else None,
    }


def expected(c, credit_linux: bool):
    hip, avail = c["hip_free"], c["avail"]
    if hip is None or avail is None:
        return None
    if hip <= avail:
        return hip
    credit = c["win_credit"] or (c["linux_credit"] if credit_linux else None) or 0
    return min(hip, avail + credit)


def table(obs):
    rows = ["| state | case | HIP free | MemAvailable (backend) | win credit | linux credit | cap input to reserve | budget |",
            "|---|---|---|---|---|---|---|---|"]
    for n, o in states(obs).items():
        for case in ("natural", "forced"):
            c = cap_inputs(o.get(case))
            if c is None:
                rows.append(f"| {n} | {case} | {o.get(case, {}).get('error', o.get('forced_skip', o.get('backend_error', 'missing')))[:120]} |||||||")
                continue
            rows.append(f"| {n} | {case} | {c['hip_free']} | {c['avail']} | {c['win_credit']} | {c['linux_credit']} | {c['pre_reserve']} | {c['final']} |")
    rows.append("")
    for n, o in states(obs).items():
        amd = [s for s in o.get("sysfs", []) if s.get("vendor", "").lower() == "0x1002"]
        rows.append(f"- {n}: sysfs AMD cards {amd}; ballast {o.get('ballast_mib')} MiB; reader direct {o.get('linux_reader_direct')}; arch {o.get('arch')}; torch {o.get('torch')} hip {o.get('hip')}")
    return "\n".join(rows)
