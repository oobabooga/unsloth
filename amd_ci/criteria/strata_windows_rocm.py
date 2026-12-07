"""Criteria: managed Strata on Windows + AMD ROCm (issue 21388): gate open, install, load, generate."""

from __future__ import annotations

TITLE = "Managed Strata engine on Windows x64 with an AMD GPU"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    head = obs.get("head") or {}
    g = head.get("gate") or {}
    torch = g.get("torch") or {}
    return [
        ("head ran on Windows", head.get("system") == "Windows", str(head.get("system"))),
        ("Studio torch is ROCm and sees the GPU",
         bool(torch.get("hip")) and bool(torch.get("cuda_available")),
         f"hip={torch.get('hip')} name={torch.get('name')} arch={torch.get('arch')}"),
        ("gpu_platform reads rocm", g.get("gpu_platform") == "rocm", str(g.get("gpu_platform"))),
    ]


def _cell(o: dict, k: str) -> str:
    s = o.get(k)
    if not isinstance(s, dict):
        return "-"
    return ("ok" if s.get("ok") else "FAIL: " + str(s.get("error"))[:160]) + f" ({s.get('seconds')}s)"


def table(obs: dict) -> str:
    rows = ["| state | support_reason | install | load | generate | reply |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        gen = o.get("generate") or {}
        rows.append(f"| {name} | {(o.get('gate') or {}).get('support_reason')} | {_cell(o, 'install')} "
                    f"| {_cell(o, 'load')} | {_cell(o, 'generate')} | {str(gen.get('content'))[:80]} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    if (head.get("gate") or {}).get("support_reason") is not None:
        return True, f"head refuses Strata: {head['gate']['support_reason']}"
    for stage in ("install", "load", "generate"):
        s = head.get(stage) or {}
        if not s.get("ok"):
            return True, f"head {stage} failed: {str(s.get('error'))[:300]}"
    reply = str((head.get("generate") or {}).get("content") or "")
    if "42" not in reply:
        return True, f"head generated but the reply lacks 42: {reply[:200]!r}"
    return False, f"Strata installed, loaded and answered {reply.strip()[:60]!r} on Windows ROCm"
