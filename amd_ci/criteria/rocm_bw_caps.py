#!/usr/bin/env python3
"""Criteria: Studio's MXFP8 gate on ROCm (judges probes/rocm_bw_caps_probe.py; base = origin/main, head = base + diff).

Defect: gfx1151 reports capability (11, 5), which passes the sm_100 MXFP8 gate, so mxfp8_runtime_reason runs its
on-device e8m0 torch._scaled_mm probe; the probe fails on this card and a failure is not cached, so every call
allocates and probes again.
base_shows_defect: on gfx1151 every one of the 5 calls ran the probe (>= 1 probe tensor each) and none kept MXFP8.
head_is_fixed: no call allocated a probe tensor or reached torch._scaled_mm / mx_quantize_activation, the loads made
the same backend choice as the base (None: dense path), NVFP4 never resolved to flashinfer and never tried to import
it, and the dense output hash equals the base's.
"""

from __future__ import annotations

TITLE = "gfx1151 Linux: Studio MXFP8 / NVFP4 Blackwell gates on ROCm"
MODE = "differential"
NEEDS = ["gpu", "rocm", "linux"]


def _calls(o):
    return ((o or {}).get("mxfp8") or {}).get("calls") or []


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: probe ran without error on ROCm gfx1151",
                    not o.get("error") and bool(o.get("hip") or o.get("is_rocm_torch"))
                    and str(o.get("arch", "")).startswith("gfx1151"),
                    f"{o.get('torch')} hip {o.get('hip')} {o.get('arch')} cap {o.get('capability')} "
                    f"{str(o.get('error') or '')[:200]}"))
        out.append((f"{name}: imported its own checkout", bool(o.get("module_in_checkout")), str(o.get("module_file"))))
        out.append((f"{name}: torch has float8_e8m0fnu (the gate is reached)", bool(o.get("has_e8m0")), ""))
        out.append((f"{name}: 5 gate calls observed", len(_calls(o)) == 5, str(len(_calls(o)))))
    return out


def base_shows_defect(base):
    calls = _calls(base)
    ran = [c.get("randn", 0) for c in calls]
    hit = bool(calls) and all(r >= 1 for r in ran) and all(c.get("reason") for c in calls)
    return hit, f"probe tensors per call {ran}; reasons {[str(c.get('reason'))[:80] for c in calls[:2]]}"


def head_is_fixed(head, base = None):
    calls = _calls(head)
    zero = bool(calls) and all(c.get("randn", 0) == 0 and c.get("scaled_mm", 0) == 0 and c.get("mx_quant", 0) == 0
                               for c in calls)
    refused = all(c.get("reason") for c in calls)
    loads = [ld.get("out") for ld in (head.get("backends") or [])]
    same = base is None or loads == [ld.get("out") for ld in ((base or {}).get("backends") or [])]
    nv = head.get("nvfp4") or {}
    nv_ok = nv.get("backend") != "flashinfer" and nv.get("flashinfer_import") == 0 and not (nv.get("comfy") or [None])[0]
    dense = base is None or head.get("dense_sha256") == (base or {}).get("dense_sha256")
    ok = zero and refused and same and nv_ok and dense and bool(loads)
    return ok, (f"probe-free calls {zero}, refused {refused}, same load choice {same} ({loads[:1]}), nvfp4 "
                f"{nv.get('backend')} imports {nv.get('flashinfer_import')}, dense hash equal {dense}")


def table(obs):
    rows = ["| state | arch | call | reason | probe tensors | _scaled_mm | seconds |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for i, c in enumerate(_calls(o)):
            rows.append(f"| {name} | {o.get('arch')} | {i} | {str(c.get('reason'))[:90]} | {c.get('randn')} | "
                        f"{c.get('scaled_mm')} | {c.get('seconds')} |")
        for i, ld in enumerate(o.get("backends") or []):
            rows.append(f"| {name} | load | {i} | {ld.get('out')} | {ld.get('randn')} | {ld.get('scaled_mm')} | "
                        f"{ld.get('seconds')} |")
        nv = o.get("nvfp4") or {}
        rows.append(f"| {name} | nvfp4 | - | {nv.get('backend')}: {str(nv.get('reason'))[:90]} | "
                    f"imports {nv.get('flashinfer_import')} | - | - |")
        rows.append(f"| {name} | dense | - | sha256 {str(o.get('dense_sha256'))[:16]} protect "
                    f"'{o.get('protect_default')}' | - | - | - |")
    return "\n".join(rows)
