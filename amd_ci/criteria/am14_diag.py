#!/usr/bin/env python3
"""Criteria (diagnostic): where does Unsloth block compile's first training step go on ROCm gfx1151?
Code-identical states; base g_on vs head g_on is the A/A pair. Informational: green once every arm reported."""
from __future__ import annotations
import statistics

TITLE = "AM14 gfx1151: Windows vs Linux step decomposition (BLAS backend, micro kernels, A/A)"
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
    rows = ["| state | arm | stage | load s | step1 s | steady median s | prof wall s/step | device busy s/step | events/step | peak alloc MiB | lora sha | losses | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    extra = []
    for name in ("base", "head"):
        for m, c in _cells(obs.get(name)).items():
            st = c.get("step_s") or []
            pr = c.get("prof") or {}
            rows.append(f"| {name} | {m} | {c.get('stage')} | {c.get('load_s')} | {st[0] if st else None} | {c.get('steady_median_s')} | "
                        f"{pr.get('wall_s_per_step')} | {pr.get('device_busy_s_per_step')} | {pr.get('device_events_per_step')} | {c.get('peak_alloc_mib')} | "
                        f"{c.get('lora_sha')} | {[round(x, 4) for x in (c.get('losses') or [])][:5]} | {(c.get('error') or '')[:160]} |")
            extra.append(f"\n### {name}/{m} top device kernels (name, ms/step, calls/step)\n")
            extra += [f"- {r}" for r in (pr.get("top_device") or [])[:30]]
            extra.append(f"\n### {name}/{m} top CPU self (name, ms/step, calls/step)\n")
            extra += [f"- {r}" for r in (pr.get("top_cpu_self") or [])[:20]]
            extra.append(f"\nsteps {st}\nrecompiles {c.get('n_recompile_lines')} graph breaks {c.get('n_graph_break_lines')} counters {str(c.get('dynamo_counters'))[:1500]}")
    for name in ("base", "head"):
        for m, c in _cells(obs.get(name)).items():
            if "gemm_start" in c or "error" in c and "step_s" not in c:
                extra.append(f"\n### {name}/{m} micro\n")
                extra.append("```\n" + __import__("json").dumps({k: v for k, v in c.items() if k not in ("stdout_tail", "stderr_tail", "unsloth_lines", "recompile_reasons")}, default = str)[:6000] + "\n```")
            else:
                extra.append(f"\n{name}/{m} blas {c.get('blas_lib')} state {c.get('rocm_blas_state')} env {c.get('alloc_env')}")
    env = next((c for n in ("base", "head") for c in _cells(obs.get(n)).values() if c.get("torch")), {})
    rows += ["", f"torch {env.get('torch')} hip {env.get('hip')} triton {env.get('triton')} device {env.get('device')} {env.get('arch')} tf {env.get('transformers')} trl {env.get('trl')} bnb {env.get('bitsandbytes')}"]
    return "\n".join(rows + extra)
