#!/usr/bin/env python3
"""Criteria (diagnostic): where does Unsloth block compile's first training step go on ROCm gfx1151?
Code-identical states; base g_on vs head g_on is the A/A pair. Informational: green once every arm reported."""
from __future__ import annotations
import statistics

TITLE = "gfx1151: fla autotune + GDN self-check specialisation diagnostic (Qwen3.5-0.8B packed GGUF LoRA)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _cells(o)
        out.append((f"{name} ran arms", bool(cs), str(sorted(cs))))
        for m, c in cs.items():
            f = str(c.get("unsloth_file") or "")
            out.append((f"{name}/{m} imported the state's unsloth", bool(f) and f.startswith(str(o.get("checkout"))),
                        f or str(c.get("error"))[:200]))
    return out


def base_shows_defect(base):
    return False


def head_is_fixed(head):
    return True


def state_is_fixed(name, obs):
    return True


def head_is_worse(base, head):
    return False, "diagnostic"


def table(obs):
    rows = ["| state | arm | stage | load s | step s | swap | unique graphs | recompiles (log) | graph breaks | kernels | triton bins | step1 samples | step1 in-process triton compiles | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for m, c in _cells(obs.get(name)).items():
            fin = c.get("final") or {}
            st = fin.get("stats") or {}
            smp = (c.get("samples") or {}).get("step1") or {}
            rows.append(f"| {name} | {m} | {c.get('stage')} | {c.get('load_s')} | {c.get('step_s')} | {len(c.get('swap_indices') or [])} | "
                        f"{st.get('unique_graphs')} | {c.get('n_recompile_lines')} | {c.get('n_graph_break_lines')} | "
                        f"{fin.get('generated_kernel_count')} | {fin.get('triton_binaries')} | {smp} | {(c.get('compiles') or {}).get('step1')} | {(c.get('error') or '')[:160]} |")
    env = next((c for n in ("base", "head") for c in _cells(obs.get(n)).values() if c.get("torch")), {})
    rows += ["", f"torch {env.get('torch')} hip {env.get('hip')} triton {env.get('triton')} device {env.get('device')} "
                 f"cpus {env.get('cpu_count')}/{env.get('sched_cpus')}", f"inductor {env.get('inductor_config')}"]
    return "\n".join(rows)
