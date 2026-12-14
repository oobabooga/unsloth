#!/usr/bin/env python3
"""Criteria: PR 22924 Qwen4 ROCm f16 KV floor on real gfx1151 hardware.

The real host is an APU, so the floor must NOT fire there (base == head, q8_0).
With the APU set emptied (a discrete card's reading) the head keeps f16 while
the base steps, which proves the real vendor / classification probes let it in.
"""

from __future__ import annotations

TITLE = "Qwen4 Auto KV pick on ROCm (real probes), base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "discrete_gpu", "multi_gpu", "nvidia"]


def _s(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _s(obs)
    out = []
    for name in ("base", "head"):
        o = st.get(name) or {}
        r = o.get("real") or {}
        ok = bool(o.get("hip")) and not o.get("import_error")
        out.append((f"{name}: ROCm torch, checkout imported", ok, f"hip={o.get('hip')} arch={o.get('arch')}"))
        for p in ("plan_real", "plan_discrete"):
            e = (o.get(p) or {}).get("error")
            out.append((f"{name}: {p} planned", not e and (o.get(p) or {}).get("ctx", 0) > 0, (e or "")[-300:]))
    h = st.get("head") or {}
    hr = h.get("real") or {}
    out.append(("head: ROCm classification answered", hr.get("classification_answered") is True, str(hr)))
    out.append(("head: real APU set non-empty (gfx1151 is an APU)", bool(hr.get("apu_ids")), str(hr.get("apu_ids"))))
    calls = (h.get("plan_discrete") or {}).get("gate_calls") or []
    out.append(("head: gate consulted on the discrete plan", bool(calls), str(calls)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | real: K/V ctx | discrete-reading: K/V ctx | vendors | APU ids | classified | gate calls (real / discrete) |",
            "|---|---|---|---|---|---|---|"]
    for n, o in _s(obs).items():
        r = o.get("real") or {}
        pr, pd = o.get("plan_real") or {}, o.get("plan_discrete") or {}
        rows.append(
            f"| {n} | {pr.get('k')}/{pr.get('v')} {pr.get('ctx')} | {pd.get('k')}/{pd.get('v')} {pd.get('ctx')} | "
            f"{r.get('vendors')} | {r.get('apu_ids')} | {r.get('classification_answered')} | "
            f"{pr.get('gate_calls')} / {pd.get('gate_calls')} |"
        )
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    br, hr = base.get("plan_real") or {}, head.get("plan_real") or {}
    bd, hd = base.get("plan_discrete") or {}, head.get("plan_discrete") or {}
    key = lambda p: (p.get("k"), p.get("v"), p.get("ctx"))  # noqa: E731
    if key(br) != key(hr):
        return True, f"APU plan moved: base {key(br)} head {key(hr)}"
    if any(c.get("result") for c in hr.get("gate_calls") or []):
        return True, "gate fired on the real APU"
    vendors = (head.get("real") or {}).get("vendors")
    if vendors == ["amd"] and hd.get("k") is not None:
        return True, f"AMD-only host, discrete reading: head kept {key(hd)}, expected f16"
    return False, (
        f"APU plan identical {key(hr)}; discrete reading base {key(bd)} -> head {key(hd)}; vendors {vendors}"
    )
