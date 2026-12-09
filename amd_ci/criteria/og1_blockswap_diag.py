#!/usr/bin/env python3
"""Diagnostic (regression mode, never judges a change): Unsloth block swap (host tier + prefetch, disk tier with
in-place GGUF reads) on ROCm gfx1151, unified-memory guard bypassed in the probe. Pairs with
probes/og1_blockswap_probe.py (head state only; base records `skipped`).
Gates: the head ran on HIP gfx1151, the pinned unsloth clone was used, pytest produced results, every arm wrote a
cell JSON. Whether the arms trained (and match) is reported, not gated: that is the finding.
"""

from __future__ import annotations

TITLE = "Diagnostic: Unsloth block swap (host / disk tier) on ROCm gfx1151, UMA guard bypassed"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    env = h.get("env") or {}
    arms = h.get("arms") or {}
    out = [
        ("head on HIP gfx1151", bool(env.get("hip")) and str(env.get("arch") or "").startswith("gfx1151")
         and env.get("cuda_available") is True, str(env)),
        ("pinned unsloth clone", (h.get("unsloth_clone") or {}).get("ok") is True, str(h.get("unsloth_clone"))),
        ("requested pytest files ran", bool((h.get("pytest_req") or {}).get("per_file")),
         str({k: v for k, v in (h.get("pytest_req") or {}).items() if k in ("per_file", "stderr_tail")})[:1500]),
        ("GGUF downloaded", bool((h.get("download") or {}).get("path")), str(h.get("download"))[:1500]),
    ]
    for a in ("a_off", "b_host", "c_disk"):
        r = arms.get(a) or {}
        out.append((f"arm {a} wrote a cell JSON", isinstance(r.get("cell"), dict),
                    f"rc {r.get('rc')} {r.get('cell_error')} {str(r.get('log_tail'))[-800:]}"))
    return out


def _losses(cell):
    ls = (cell or {}).get("losses") or {}
    return [ls[k] for k in sorted(ls, key = lambda x: int(x))]


def _place(cell):
    steps = (cell or {}).get("swap_steps") or []
    s = (cell or {}).get("swap_after_train") or (cell or {}).get("swap_after_peft") or {}
    last = steps[-1] if steps else {}
    return s, last, steps


def table(obs):
    h = obs.get("head") or {}
    arms = h.get("arms") or {}
    base = _losses((arms.get("a_off") or {}).get("cell"))
    rows = ["| arm | ok | stage / error | loss first / last | max abs diff vs a | s/step | placement (state counts) | swapped "
            "| disk_layers | disk_inplace_bytes | disk_read_bytes (last step) | copy_bytes (last step) | peak VRAM alloc MiB "
            "| peak RSS MiB |", "|" + "---|" * 14]
    for a in ("a_off", "b_host", "c_disk"):
        c = (arms.get(a) or {}).get("cell") or {}
        ls = _losses(c)
        diff = max((abs(x - y) for x, y in zip(ls, base)), default = None) if ls and base and a != "a_off" else None
        s, last, _ = _place(c)
        rows.append(f"| {a} | {c.get('ok')} | {c.get('stage')} {str(c.get('error') or '')[:200]} "
                    f"| {ls[0] if ls else None} / {ls[-1] if ls else None} | {diff} | {c.get('s_per_step_median')} "
                    f"| {s.get('state_counts')} | {s.get('swapped')} | {s.get('disk_layers')} | {s.get('disk_inplace_bytes')} "
                    f"| {last.get('disk_read_bytes')} | {last.get('copy_bytes')} | {c.get('peak_vram_alloc_mib')} "
                    f"| {c.get('peak_host_rss_mib')} |")
    rows.append("")
    rows.append(f"compile control (rc {h.get('compile_ctl_rc')}): {h.get('compile_ctl')}; gguf pip rc {h.get('gguf_pip_rc')}")
    for k in ("pytest_req", "pytest_prefetch_stats", "pytest_extra"):
        r = h.get(k) or {}
        rows.append(f"{k}: passed {r.get('n_passed')} failed {r.get('n_failed')} skipped {r.get('n_skipped')} per_file {r.get('per_file')}")
        for tid in (r.get("failed") or []) + (r.get("errors") or []):
            rows.append(f"  FAIL {tid}: {str((r.get('fail_msgs') or {}).get(tid))[:300]}")
    return "\n".join(rows)


def head_is_worse(base, head):
    arms = (head or {}).get("arms") or {}
    return False, "diagnostic only: " + ", ".join(f"{a} ok={((r or {}).get('cell') or {}).get('ok')}" for a, r in arms.items())
