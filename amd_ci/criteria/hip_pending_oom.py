#!/usr/bin/env python3
"""Criteria: a Triton HIP allocation refusal that leaves a REAL pending hipErrorOutOfMemory must not poison the
MIOpen fallback (conv3d) or the next launch (H3 fused decoder guard).

Base: the conv3d fallback runs with the error still pending, so the forward raises or the next torch launch raises
"HIP error: out of memory"; the H3 guard re-raises / runs stock with the error pending.
Head: the error is consumed, MIOpen returns F.conv3d's output, nothing stays pending.
Gates make sure the pending error is real on this ROCm (calibration) and the injected path was reached.
"""

from __future__ import annotations

TITLE = "Pending HIP OOM after a Triton refusal (conv3d MIOpen fallback, H3 guard)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu", "nvidia", "mig", "xpu", "mlx"]


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list:
    st = _states(obs)
    out = []
    out.append(("gfx1151 ROCm torch in every state",
                all(str(v.get("arch") or "").startswith("gfx1151") and v.get("hip") for v in st.values()),
                ", ".join(f"{k}={v.get('arch')}/{v.get('hip')}" for k, v in st.items())))
    cal = {k: v.get("calib", {}) for k, v in st.items()}
    out.append(("hipMalloc(huge) leaves a real pending hipErrorOutOfMemory (2) that the next torch launch raises",
                all(c.get("hipMalloc_rc") == 2 and c.get("peek_after_malloc") == 2 and c.get("next_launch_error")
                    for c in cal.values()),
                "; ".join(f"{k}: rc={c.get('hipMalloc_rc')} peek={c.get('peek_after_malloc')} "
                          f"next={c.get('next_launch_error')} err={c.get('error')}" for k, c in cal.items())))
    conv = {k: v.get("conv", {}) for k, v in st.items()}
    out.append(("injected conv3d refusal reached in every state (wrapper installed, proxy launch called)",
                all(c.get("installed", 0) >= 1 and c.get("injected_calls", 0) >= 1 for c in conv.values()),
                "; ".join(f"{k}: installed={c.get('installed')} injected={c.get('injected_calls')} "
                          f"err={c.get('error')}" for k, c in conv.items())))
    return out


def _conv_clean(c: dict) -> bool:
    return (c.get("forward_error") is None and c.get("output_equal") is True and c.get("pending_after") == 0
            and c.get("next_launch_error") is None)


def _h3_clean(h: dict) -> bool:
    return h.get("pending_after") == 0 and h.get("next_launch_error") is None and "error" not in h


def table(obs: dict) -> str:
    rows = ["| state | scenario | forward/guard error | output == F.conv3d | pending after | next launch error | counts / calls |",
            "|---|---|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        e = v.get("engaged", {})
        rows.append(f"| {name} | engaged (real Triton) | {e.get('error')} | max|d|={e.get('max_abs_diff_vs_conv3d')} | - | - | "
                    f"{e.get('counts')} triton={e.get('triton_kernels_loaded')} |")
        c = v.get("conv", {})
        rows.append(f"| {name} | conv injected | {c.get('forward_error') or c.get('error')} | {c.get('output_equal')} | "
                    f"{c.get('pending_after')} | {c.get('next_launch_error')} | {c.get('counts')} |")
        for s in ("h3_full", "h3_short"):
            h = v.get(s, {})
            rows.append(f"| {name} | {s} | {h.get('guard_error') or h.get('error')} | - | {h.get('pending_after')} | "
                        f"{h.get('next_launch_error')} | {h.get('calls')} resolver={h.get('host_pinning_resolver_found')} {h.get('host_pinning_resolver_path')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return not _conv_clean(base.get("conv", {})) or not all(_h3_clean(base.get(s, {})) for s in ("h3_full", "h3_short"))


def head_is_fixed(head: dict) -> bool:
    return _conv_clean(head.get("conv", {})) and all(_h3_clean(head.get(s, {})) for s in ("h3_full", "h3_short"))
