#!/usr/bin/env python3
"""Criteria for probes/mixed_arch_import_probe.py (unslothai/unsloth#23488).

Defect: with the device's kernel pack missing, `import unsloth` dies natively (the fused SDPA probe
launches on a GPU torch has no kernels for). Fixed: the import completes and warns. Gated on the
control import (pack intact) succeeding and the pack really being moved and restored."""

from __future__ import annotations

TITLE = "Windows ROCm: import unsloth when the GPU's kernel pack is missing"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "multi_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        c = o.get("control") or {}
        out.append((f"{name}: control import (pack intact) ok", bool(c.get("import_ok")) and c.get("rc") == 0,
                    f"rc={c.get('rc')} arch={c.get('arch')}"))
        out.append((f"{name}: device kernel pack moved", bool(o.get("simulated")),
                    f"packs={o.get('packs_before')} during={o.get('packs_during')} {o.get('sim_error', '')}"))
        out.append((f"{name}: pack restored", bool(o.get("restored")), str(o.get("restored"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | control rc | missing-pack rc | import ok | warned |", "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        s = o.get("sim") or {}
        rows.append(f"| {name} | {(o.get('control') or {}).get('rc')} | {s.get('rc')} | "
                    f"{s.get('import_ok')} | {s.get('warning') or s.get('warned')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    s = base.get("sim") or {}
    return bool(base.get("simulated")) and not s.get("import_ok") and s.get("rc") not in (0, None)


def head_is_fixed(head: dict) -> bool:
    s = head.get("sim") or {}
    return bool(head.get("simulated")) and s.get("rc") == 0 and bool(s.get("import_ok")) and bool(s.get("warned"))
