"""Criteria: the Strata Windows GPU-order guard stays out of the way on a single-adapter box."""

from __future__ import annotations

TITLE = "Strata Windows GPU-order guard on a real gfx1151 box"
MODE = "regression"
NEEDS = ["gpu", "multi_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    s = _states(obs)
    head = s.get("head") or {}
    return [
        ("every state imported its checkout", all("error" not in v for v in s.values()),
         "; ".join(f"{k}: {v.get('error')}" for k, v in s.items() if v.get("error"))),
        ("head has the guard", bool(head.get("has_guard")), str(head.get("module_file"))),
        ("head's adapter scan answered", isinstance(head.get("adapter_names"), list),
         repr(head.get("adapter_names"))),
    ]


def table(obs: dict) -> str:
    rows = ["| state | adapters (WMI, AMD) | HIP devices | usable | scan s | validate_load |",
            "|---|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        rows.append(
            f"| {name} | {v.get('adapter_names')} | {[d['name'] for d in v.get('devices') or []]} "
            f"| {v.get('usable')} | {v.get('adapter_scan_s')} | "
            f"{v.get('validate_load', v.get('validate_load_error'))} |"
        )
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    if head.get("usable") is not None:
        return True, f"guard narrowed a single-adapter box to {head.get('usable')}"
    if base.get("validate_load") != head.get("validate_load"):
        return True, f"default pick moved: {base.get('validate_load')} -> {head.get('validate_load')}"
    if base.get("validate_load_error") != head.get("validate_load_error"):
        return True, f"load error changed: {base.get('validate_load_error')!r} -> {head.get('validate_load_error')!r}"
    return False, "guard returned None; default pick and errors identical to base"
