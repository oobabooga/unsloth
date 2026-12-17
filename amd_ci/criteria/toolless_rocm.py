"""Criteria: explicit ROCm with the tools hidden. Base: ROCm unavailable (defect). Head: ROCm
available with the same arch the real rocminfo probe picks; Automatic unchanged."""
from __future__ import annotations

TITLE = "Explicit ROCm pick on gfx1151 with rocminfo / amd-smi hidden"
MODE = "differential"
NEEDS = ["gpu"]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states = {n: v for n, v in obs.items() if not n.startswith("_")}
    out = [("no probe errors", all("error" not in v for v in states.values()),
            "; ".join(v.get("error", "") for v in states.values() if "error" in v))]
    out.append(("real host has ROCm via tools", all((v.get("real_host") or {}).get("has_rocm") for v in states.values()),
                ", ".join(f"{n}={(v.get('real_host') or {}).get('rocm_gfx_target')}" for n, v in states.items())))
    out.append(("hiding the tools hides ROCm from detect_host",
                all((v.get("toolless_host") or {}).get("has_rocm") is False for v in states.values()), ""))
    out.append(("/dev/kfd openable", all(v.get("kfd_rw") for v in states.values()), ""))
    return out


def table(obs: dict) -> str:
    rows = ["| state | real pick | toolless explicit rocm | gfx | targets | auto has_rocm | toolless blocker |",
            "|---|---|---|---|---|---|---|"]
    for n, v in obs.items():
        if n.startswith("_"):
            continue
        r, a = v.get("route_rocm") or {}, v.get("route_auto") or {}
        b = v.get("toolless_blocker")
        rows.append(f"| {n} | {(v.get('real_host') or {}).get('rocm_gfx_target')} | {r.get('has_rocm')} | "
                    f"{r.get('rocm_gfx_target')} | {r.get('rocm_gfx_targets')} | {a.get('has_rocm')} | {b[0] if b else None} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return (base.get("route_rocm") or {}).get("has_rocm") is False


def head_is_fixed(head: dict) -> bool:
    r, a = head.get("route_rocm") or {}, head.get("route_auto") or {}
    real = (head.get("real_host") or {}).get("rocm_gfx_target")
    return (
        r.get("has_rocm") is True
        and r.get("rocm_gfx_target") == real
        and a.get("has_rocm") is False
        and head.get("toolless_blocker") is None
    )
