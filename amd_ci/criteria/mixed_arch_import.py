#!/usr/bin/env python3
"""Criteria for probes/mixed_arch_import_probe.py (unslothai/unsloth#23488).

A variant reproduces the uncovered-GPU host only when a plain kernel launch fails with the device's
pack moved. Defect: base `import unsloth` dies there. Fixed: head imports and warns in every
reproducing variant."""

from __future__ import annotations

TITLE = "Windows ROCm: import unsloth when the GPU's kernel pack is missing"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "multi_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _repro(o: dict) -> dict:
    return {n: v for n, v in (o.get("variants") or {}).items()
            if v.get("kernel") and not v["kernel"].get("kernel_ok")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        c = o.get("control") or {}
        out.append((f"{name}: control import (pack intact) ok", bool(c.get("import_ok")) and c.get("rc") == 0,
                    f"rc={c.get('rc')} arch={c.get('arch')}"))
        out.append((f"{name}: device kernel pack moved", bool(o.get("simulated")), f"packs={o.get('packs_before')}"))
        out.append((f"{name}: pack restored", bool(o.get("restored")), str(o.get("restored"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | variant | packs | kernel rc | import rc | import ok | warning |", "|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for vn, v in (o.get("variants") or {}).items():
            k, s = v.get("kernel") or {}, v.get("sim") or {}
            rows.append(f"| {name} | {vn} | {v.get('packs_during')} | {k.get('rc')} | {s.get('rc')} | "
                        f"{s.get('import_ok')} | {(s.get('warning') or '')[:160]} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return any(not v["sim"].get("import_ok") and v["sim"].get("rc") not in (0, None)
               for v in _repro(base).values())


def head_is_fixed(head: dict) -> bool:
    r = _repro(head)
    return bool(r) and all(v["sim"].get("rc") == 0 and v["sim"].get("import_ok") and v["sim"].get("warned")
                           for v in r.values())
