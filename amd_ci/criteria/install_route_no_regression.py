#!/usr/bin/env python3
"""Criteria: does the head's Windows installer route this AMD box worse than the base?

Pairs with probes/install_route_probe.py. Regression mode: the base is the merge base,
so "no worse" is the claim, and every row the table shows is read from the installer's
own transcript at that state.

Route mode (real gfx1151): the torch index and family, the install exit, whether the
installed torch sees the GPU and multiplies correctly, and whether the product's own
`unsloth studio update --local` succeeds and keeps the same torch tag.
Hybrid mode (fake nvidia-smi over the real AMD GPU): only the decision is compared,
since the run is stopped at the torch download on purpose.
"""

from __future__ import annotations

TITLE = "Windows install route on gfx1151, base versus head"
MODE = "regression"
# Every capability the change touches, not only what the host has; capability.py
# renders what the host could not answer from this list.
NEEDS = ["windows", "rocm", "windows_rocm_wddm"]

_STATES = ("base", "head", "merge")


def _torch(o: dict, key: str = "torch_check") -> dict:
    return o.get(key) or {}


def _gpu_ok(o: dict) -> bool:
    t = _torch(o)
    return bool(t.get("cuda_available")) and bool(t.get("matmul_ok"))


def _update_ok(o: dict) -> bool:
    u = o.get("update") or {}
    return u.get("rc") == 0 and not u.get("timed_out")


def _install_ok(o: dict) -> bool:
    return o.get("install_rc") == 0 and not o.get("timed_out")


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in _STATES:
        o = obs.get(name)
        if o is None:
            if name == "merge":
                continue
            out.append((f"{name} probe produced observations", False, "state missing"))
            continue
        crashed = o.get("_probe_rc") not in (0, None) or o.get("_parse_error") \
            or o.get("_missing_output") or o.get("spawn_error") or o.get("error")
        out.append((f"{name} probe ran without crashing", not crashed,
                    f"probe rc={o.get('_probe_rc')}"
                    + (f"; {o.get('_parse_error') or o.get('spawn_error') or o.get('error')}"
                       if crashed else "")))
        out.append((f"{name} installer reached the GPU decision", bool(o.get("gpu_line")),
                    f"gpu step: {o.get('gpu_line')!r}; install rc={o.get('install_rc')}"
                    f"{'; TIMED OUT' if o.get('timed_out') else ''}"))
        if o.get("mode") == "hybrid":
            # Non-vacuity: a hybrid run where the fake was never asked proves nothing
            # about NVIDIA-over-AMD precedence.
            n = o.get("fake_smi_invocations") or 0
            out.append((f"{name} fake nvidia-smi was invoked", n > 0, f"{n} invocations"))
    return out


def _cell(v) -> str:
    if v is None or v == "":
        return "-"
    return str(v).replace("|", "/")


def table(obs: dict) -> str:
    rows = ["| state | mode | route (gpu step) | gfx | index | install rc | torch | cuda avail "
            "| device | matmul ok (max diff) | update rc / tag | duration s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in _STATES:
        o = obs.get(name)
        if not o:
            continue
        t = _torch(o)
        u = o.get("update") or {}
        mm = "-"
        if "matmul_ok" in t:
            mm = f"{'yes' if t['matmul_ok'] else 'NO'} ({t.get('matmul_max_abs_diff', 0):.2e})"
        rc = _cell(o.get("install_rc")) + (" TIMEOUT" if o.get("timed_out") else "")
        upd = "-" if o.get("mode") == "hybrid" else \
            f"{_cell(u.get('rc'))}{' TIMEOUT' if u.get('timed_out') else ''} / {_cell(u.get('torch_tag'))}"
        rows.append(
            f"| {name} | {_cell(o.get('mode'))} | {_cell(o.get('gpu_line'))} | {_cell(o.get('gfx'))} "
            f"| {_cell(o.get('torch_index_url'))} | {rc} | {_cell(t.get('torch'))} "
            f"| {_cell(t.get('cuda_available'))} | {_cell(t.get('device_name'))} | {mm} "
            f"| {upd} | {_cell(o.get('duration_s'))} |")
    notes = []
    for name in _STATES:
        o = obs.get(name) or {}
        if o.get("mode") == "hybrid":
            notes.append(f"{name}: fake nvidia-smi invoked {o.get('fake_smi_invocations', 0)} times")
        a = _torch(o, "torch_check_after_update")
        if a:
            notes.append(f"{name}: after update torch {a.get('torch')}, cuda avail "
                         f"{a.get('cuda_available')}, matmul ok {a.get('matmul_ok')}")
        if o.get("error_lines"):
            notes.append(f"{name}: installer errors: " + "; ".join(o["error_lines"][:3]))
    return "\n".join(rows) + ("\n\n" + "\n".join(f"- {n}" for n in notes) if notes else "")


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    problems: list[str] = []
    hybrid = base.get("mode") == "hybrid" or head.get("mode") == "hybrid"
    if base.get("family") != head.get("family"):
        problems.append(f"torch family differs: base {base.get('family')} vs head {head.get('family')}")
    if base.get("torch_index_url") != head.get("torch_index_url"):
        problems.append(f"torch index differs: base {base.get('torch_index_url')} vs "
                        f"head {head.get('torch_index_url')}")
    if hybrid and base.get("gpu_line") != head.get("gpu_line"):
        problems.append(f"route differs: base {base.get('gpu_line')!r} vs head {head.get('gpu_line')!r}")
    if not hybrid:
        if _install_ok(base) and not _install_ok(head):
            problems.append(f"head install failed (rc {head.get('install_rc')}"
                            f"{', timed out' if head.get('timed_out') else ''}) where base succeeded")
        bt, ht = _torch(base), _torch(head)
        if bt.get("cuda_available") and not ht.get("cuda_available"):
            problems.append("head torch cannot see the GPU where base could")
        if bt.get("matmul_ok") and not ht.get("matmul_ok"):
            problems.append(f"head GPU matmul wrong or absent (max diff "
                            f"{ht.get('matmul_max_abs_diff')}) where base was correct")
        if _update_ok(base) and not _update_ok(head):
            problems.append(f"head `unsloth studio update --local` failed (rc "
                            f"{(head.get('update') or {}).get('rc')}) where base succeeded")
        bu, hu = (base.get("update") or {}), (head.get("update") or {})
        if _update_ok(base) and _update_ok(head) and bu.get("torch_tag") != hu.get("torch_tag"):
            problems.append(f"update torch tag differs: base {bu.get('torch_tag')} vs "
                            f"head {hu.get('torch_tag')}")
        if _gpu_ok(_after(base)) and not _gpu_ok(_after(head)):
            problems.append("head torch lost the GPU after the update where base kept it")
    if problems:
        return True, "; ".join(problems)
    detail = (f"same route ({head.get('gpu_line')!r}, {head.get('family')}, "
              f"{head.get('torch_index_url')})")
    if not hybrid:
        detail += (f"; install ok base/head {_install_ok(base)}/{_install_ok(head)}; "
                   f"GPU torch ok {_gpu_ok(base)}/{_gpu_ok(head)}; "
                   f"update ok {_update_ok(base)}/{_update_ok(head)}")
        if not _gpu_ok(base) and not _gpu_ok(head):
            detail += ". Note GPU torch is not working at EITHER state, so it pre-dates this change"
    return False, detail


def _after(o: dict) -> dict:
    """The post-update torch check, shaped like an observation for _gpu_ok."""
    return {"torch_check": o.get("torch_check_after_update") or {}}
