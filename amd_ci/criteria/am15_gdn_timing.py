"""Criteria (diagnostic): GDN toy step medians base vs head on gfx1151, and fp32 fullgraph at each state."""
from __future__ import annotations

TITLE = "GDN gfx11 fp32 opaque op: step medians and fp32 fullgraph, base vs head"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def _runs(o):
    return (o or {}).get("runs") or []


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        runs = _runs(o)
        ck = o.get("checkout") or "<none>"
        ok = len(runs) == 2 and all(r.get("rc") == 0 and r.get("bf16_fullgraph_ms") and r.get("fp32_default_ms") for r in runs)
        out.append((f"{name} two timing runs finished", ok, str([(r.get("rc"), r.get("stderr_tail", "")[-300:]) for r in runs if r.get("rc")])[:600]))
        files = {r.get("unsloth_file") for r in runs}
        out.append((f"{name} imported its own unsloth", bool(files) and all(f and f.startswith(ck) for f in files), str(files)))
        out.append((f"{name} ran on gfx11", all(str(r.get("arch", "")).startswith("gfx11") for r in runs) and bool(runs),
                    str({r.get("arch") for r in runs})))
    return out


def table(obs):
    rows = ["| state | run | fp32 default ms (3 medians, then peak MiB) | bf16 fullgraph ms (same) | fp32 fullgraph | fp32 fullgraph ms | stats |",
            "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for i, r in enumerate(_runs(obs.get(name))):
            f = lambda k: ", ".join(f"{x:.3f}" for x in r.get(k) or [])
            rows.append(f"| {name} | {i} | {f('fp32_default_ms')} | {f('bf16_fullgraph_ms')} | {r.get('fp32_fullgraph')} | "
                        f"{f('fp32_fullgraph_ms')} | {r.get('stats')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return any(r.get("fp32_fullgraph") not in (None, "ok") for r in _runs(base))


def head_is_fixed(head):
    runs = _runs(head)
    return bool(runs) and all(r.get("fp32_fullgraph") == "ok" for r in runs)
