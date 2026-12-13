#!/usr/bin/env python3
"""Criteria: under torch.jit.trace a raw Triton launch must be declined (the trace records the torch ops, so a
replay on new input gives the stock result), while eager still launches the real kernel on the GPU.

Primary target: the ROCm heads-major copy. The H3 row modulate is judged too when it engages in eager on this card.
"""

from __future__ import annotations

TITLE = "Raw Triton launches declined under torch.jit.trace on a real ROCm tensor"
MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu", "nvidia", "mig", "xpu", "mlx"]


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list:
    st = _states(obs)
    return [
        ("gfx1151 ROCm torch in every state",
         all(str(v.get("arch") or "").startswith("gfx1151") and v.get("hip") for v in st.values()),
         ", ".join(f"{k}={v.get('arch')}/{v.get('hip')}" for k, v in st.items())),
        ("heads-major copy launches the real Triton kernel in eager in every state, bit-identical",
         all(v.get("heads_major", {}).get("eager_launches", 0) > 0 and v.get("heads_major", {}).get("eager_equal")
             for v in st.values()),
         "; ".join(f"{k}: launches={v.get('heads_major', {}).get('eager_launches')} "
                   f"equal={v.get('heads_major', {}).get('eager_equal')} err={v.get('heads_major', {}).get('error')}"
                   for k, v in st.items())),
    ]


def _fixed(o: dict) -> bool:
    return o.get("trace_error") is None and o.get("trace_launches") == 0 and o.get("replay_equal") is True


def table(obs: dict) -> str:
    rows = ["| state | kernel | eager launches | eager == stock | launches while tracing | trace error | replay == stock |",
            "|---|---|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        for k in ("heads_major", "rowmod"):
            o = v.get(k, {})
            rows.append(f"| {name} | {k} | {o.get('eager_launches')} | {o.get('eager_equal')} | {o.get('trace_launches')} | "
                        f"{o.get('trace_error') or o.get('error')} | {o.get('replay_equal')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return not _fixed(base.get("heads_major", {}))


def head_is_fixed(head: dict) -> bool:
    if not _fixed(head.get("heads_major", {})):
        return False
    rm = head.get("rowmod", {})
    if rm.get("eager_launches", 0) > 0 and rm.get("eager_equal"):
        return _fixed(rm)
    return True
