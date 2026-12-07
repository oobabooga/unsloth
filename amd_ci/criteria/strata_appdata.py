"""Criteria: a managed Strata load on Windows must leave the user's own %APPDATA%\\Strata alone and still serve."""

from __future__ import annotations

TITLE = "Managed Strata on Windows ROCm: standalone Strata settings untouched"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]


def _served(o: dict) -> bool:
    return all((o.get(k) or {}).get("ok") for k in ("install", "load", "generate")) and "42" in str(
        (o.get("generate") or {}).get("content") or "")


def _changed(o: dict) -> list[str]:
    before, after = o.get("appdata_before") or {}, o.get("appdata_after")
    if after is None:
        return []
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        g = o.get("gate") or {}
        out.append((f"{name} on Windows ROCm, Strata offered",
                    o.get("system") == "Windows" and g.get("gpu_platform") == "rocm"
                    and g.get("support_reason") is None,
                    f"{o.get('system')} {g.get('gpu_platform')} reason={g.get('support_reason')}"))
        out.append((f"{name} snapshot taken after the load", o.get("appdata_after") is not None,
                    "load stage reached" if o.get("appdata_after") is not None else "no after snapshot"))
    out.append(("base served (so its writes come from a real load)", _served(obs.get("base") or {}),
                str((obs.get("base") or {}).get("generate"))[:200]))
    return out


def table(obs: dict) -> str:
    rows = ["| state | install | load | reply | files changed under %APPDATA%\\Strata |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ch = _changed(o)
        rows.append(f"| {name} | {(o.get('install') or {}).get('ok')} | {(o.get('load') or {}).get('ok')} "
                    f"| {str((o.get('generate') or {}).get('content'))[:40]} | {len(ch)}: {', '.join(ch[:8])} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return bool(_changed(base))


def head_is_fixed(head: dict) -> bool:
    return _served(head) and not _changed(head)
