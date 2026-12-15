#!/usr/bin/env python3
"""AMDG diagnostic (read by hand): ROCm build identity per wheel, unsloth / unsloth_zoo ROCm gate decisions with the
real wheel and with torch.version.hip forced to None, and the UNSLOTH_ROCM_TUNABLEOP=1 backward watcher on tiny
Qwen2.5-VL / Qwen3. Never judges: the gates only prove each state ran on a ROCm GPU with its own checkout."""
from __future__ import annotations

TITLE = "AMDG: ROCm hip=None gates + TunableOp watcher, gfx1151, base vs head (diagnostic)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia"]


def _ident(o):
    z = ((o or {}).get("zoo") or {}).get("zoo_none_real") or {}
    return z.get("identity") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        idn = _ident(o)
        out.append((f"{name}: zoo gate child ran on a GPU", bool(idn.get("gcnArchName")),
                    f"torch {idn.get('torch.__version__')} hip {idn.get('torch.version.hip')} "
                    f"arch {idn.get('gcnArchName')} err {idn.get('device_error')}"))
        f = str((((o.get("zoo") or {}).get("zoo_none_real")) or {}).get("unsloth_zoo_file") or "")
        out.append((f"{name}: imported its own unsloth_zoo", f.startswith(str(o.get("checkout") or "<none>")), f))
    return out


def table(obs):
    rows = ["| state | run | key | value |", "|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for grp in ("zoo", "core"):
            for tag, r in (o.get(grp) or {}).items():
                for k, v in r.items():
                    if k in ("identity", "log_tail", "import_tb", "sim", "which", "fake_arch", "wall_s"):
                        continue
                    rows.append(f"| {name} | {tag} | {k} | {str(v)[:160]} |")
        for kind, r in (o.get("tunable") or {}).items():
            if isinstance(r, dict):
                ph = [(s.get("phase"), s.get("tuning_on")) for s in r.get("steps") or []]
                rows.append(f"| {name} | tunable {kind} | phases | {ph} err {str(r.get('error'))[:120]} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "diagnostic only: read observations by hand"
