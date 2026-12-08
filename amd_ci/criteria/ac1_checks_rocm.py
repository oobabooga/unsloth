#!/usr/bin/env python3
"""Criteria for the ac1_* probes: named checks, lower-is-better metrics and values expected equal, base versus head.

Head is worse when: a check that passed at the base fails at the head; a check marked head_required fails at the
head; a metric (relative error) grows past base * 1.25 + 2e-3; a compare_equal value moves by more than 1%; or the
head probe died where the base did not. Gates: each state ran on a ROCm torch with a visible GPU and wrote checks.
"""

from __future__ import annotations

TITLE = "ROCm GPU checks, base versus head"
MODE = "regression"
NEEDS = ["gpu", "nvidia"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        gpu = o.get("gpu") or {}
        out.append((f"{name}: ROCm torch with a visible GPU", bool(gpu.get("hip")) and bool(gpu.get("available")),
                    str(gpu)))
        out.append((f"{name}: probe ran checks", bool(o.get("checks")) or bool(o.get("fatal")),
                    o.get("fatal") or f"{len(o.get('checks') or {})} checks"))
    return out


def table(obs: dict) -> str:
    st = _states(obs)
    names = list(st)
    rows = ["| item | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    keys = []
    for o in st.values():
        keys += [k for k in (o.get("checks") or {}) if k not in keys]
    for k in keys:
        cells = []
        for o in st.values():
            c = (o.get("checks") or {}).get(k)
            cells.append("-" if c is None else (("ok" if c["ok"] else ("n/a" if c["ok"] is None else "FAIL"))
                                                + ": " + c.get("detail", "")[:160].replace("|", "/").replace("\n", " ")))
        rows.append(f"| {k} | " + " | ".join(cells) + " |")
    for sect in ("metrics", "compare_equal", "info"):
        ks = []
        for o in st.values():
            ks += [k for k in (o.get(sect) or {}) if k not in ks]
        for k in ks:
            cells = [str((o.get(sect) or {}).get(k, "-"))[:200].replace("|", "/").replace("\n", " ") for o in st.values()]
            rows.append(f"| {sect}: {k} | " + " | ".join(cells) + " |")
    for n, o in st.items():
        if o.get("fatal"):
            rows.append(f"| fatal ({n}) | " + str(o["fatal"])[:400].replace("|", "/").replace("\n", " ") + " |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad = []
    if head.get("fatal") and not base.get("fatal"):
        bad.append("head probe died: " + str(head["fatal"])[:300])
    bc, hc = base.get("checks") or {}, head.get("checks") or {}
    for k, c in hc.items():
        if c.get("ok") is False and ((bc.get(k) or {}).get("ok") is True or c.get("head_required")):
            bad.append(f"check `{k}` fails at head: {c.get('detail', '')[:300]}")
    bm, hm = base.get("metrics") or {}, head.get("metrics") or {}
    for k, v in hm.items():
        b = bm.get(k)
        if isinstance(v, (int, float)) and isinstance(b, (int, float)) and v > b * 1.25 + 2e-3:
            bad.append(f"metric `{k}` {v:.4g} vs base {b:.4g}")
    be, he = base.get("compare_equal") or {}, head.get("compare_equal") or {}
    for k, v in he.items():
        b = be.get(k)
        if isinstance(v, (int, float)) and isinstance(b, (int, float)) and abs(v - b) > 0.01 * max(abs(b), 1e-12):
            bad.append(f"`{k}` {v:.6g} vs base {b:.6g}")
    if bad:
        return True, "; ".join(bad)
    return False, f"{len(hc)} head checks, none worse than base; metrics within tolerance"
