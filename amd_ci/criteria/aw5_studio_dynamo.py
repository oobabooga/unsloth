#!/usr/bin/env python3
"""Diagnostic AW5 G811: Studio training worker on gfx1151 Windows, the Windows ROCm blanket TORCHDYNAMO_DISABLE
(eager) vs dynamo left on. Both states run the same main SHAs; base state = repeat 1, head state = repeat 2.
Informational: reports s/step, losses, peaks, compile census per cell; head_is_worse never fails the run.
Shared Windows box (no exclusive group): timing is same-box, back to back, not exclusive.
"""
from __future__ import annotations

TITLE = "AW5 G811: Studio worker Qwen3-0.6B LoRA 30 steps on gfx1151 Windows, Windows ROCm dynamo disable on vs off"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "windows_rocm_wddm", "nvidia", "discrete_gpu", "exclusive_gpu"]


def gates(obs):
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        env = ((o.get("env") or {}).get("env") or {})
        out.append((f"{st}: environment on gfx1151 HIP torch",
                    "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (o.get("env") or {}).get("error"),
                    str(env)[:400] + " " + str((o.get("env") or {}).get("error") or "")[:300]))
        out.append((f"{st}: pinned SHAs checked out",
                    o.get("unsloth_git_head") == o.get("unsloth_sha") and o.get("zoo_git_head") == o.get("zoo_sha"),
                    f"u {o.get('unsloth_git_head')} z {o.get('zoo_git_head')} {o.get('error') or ''}"))
        pu = str((o.get("paths") or {}).get("unsloth", "?")).replace("\\", "/")
        pz = str((o.get("paths") or {}).get("zoo", "?")).replace("\\", "/")
        for c, r in (o.get("cells") or {}).items():
            v = r.get("versions") or {}
            if v:
                uf = str(v.get("unsloth_file") or "").replace("\\", "/")
                zf = str(v.get("zoo_file") or "").replace("\\", "/")
                wf = str(v.get("worker_file") or "").replace("\\", "/")
                out.append((f"{st}/{c}: imported this state's checkouts", uf.startswith(pu) and zf.startswith(pz) and wf.startswith(pu),
                            f"{uf} | {zf} | {wf}"))
        out.append((f"{st}: cells ran", bool(o.get("cells")), str(list((o.get("cells") or {}).keys()))))
    return out


def _f(x, nd = 4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def table(obs):
    rows = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        rows.append(f"- {st}: unsloth {o.get('unsloth_git_head')} zoo {o.get('zoo_git_head')} env {((o.get('env') or {}).get('env'))} "
                    f"studio_reqs rc {((o.get('env') or {}).get('steps') or {}).get('studio_reqs')}")
    rows += ["", "| state | cell | ok | steps | s/step median (6..) | mean | first5 s | wall s | loss first -> last | last grad norm | peak alloc / reserved GB | dynamo disable (env after / config) | dynamo stats | recompiles / graph breaks / tracebacks | disable line / msvc gate |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for c, r in ((obs.get(st) or {}).get("cells") or {}).items():
            k = r.get("log_census") or {}
            ls = r.get("losses") or []
            dc = (r.get("dynamo_counters") or {}).get("stats")
            rows.append(f"| {st} | {c} | {r.get('ok')} | {r.get('steps_seen')} | {_f(r.get('s_per_step'))} | {_f(r.get('s_per_step_mean'))} | {r.get('first5_s')} | {r.get('wall_s')} | "
                        f"{_f(ls[0]) if ls else '-'} -> {_f(ls[-1]) if ls else '-'} | {_f((r.get('grad_norms') or [None])[-1])} | {r.get('peak_alloc_gb')} / {r.get('peak_reserved_gb')} | "
                        f"{(r.get('env_after') or {}).get('TORCHDYNAMO_DISABLE')} / {r.get('dynamo_config_disable')} | {dc} | "
                        f"{k.get('recompiles')} / {k.get('graph_breaks')} / {k.get('tracebacks')} | {k.get('dynamo_disabled_line')} / {k.get('msvc_gate_disabled')} |")
    rows.append("")
    for st in ("base", "head"):
        for c, r in ((obs.get(st) or {}).get("cells") or {}).items():
            rows.append(f"- {st} {c} losses {[round(x, 4) for x in (r.get('losses') or []) if isinstance(x, (int, float))]}")
            rows.append(f"- {st} {c} step dts {r.get('step_dts')}")
            if r.get("graph_break_reasons"):
                rows.append(f"- {st} {c} graph break reasons {r['graph_break_reasons'][:8]}")
            if not r.get("ok"):
                rows.append(f"- {st} {c} ERROR stage {r.get('stage')}: {str(r.get('error'))[:800]!r}")
                tb = str(r.get("traceback") or r.get("log_tail") or "")[-2000:]
                rows.append("```\n" + tb + "\n```")
    return "\n".join(rows)


def head_is_worse(base, head):
    def get(o, c, k):
        return ((o.get("cells") or {}).get(c) or {}).get(k)
    e = [get(base, "eager", "s_per_step"), get(head, "eager", "s_per_step")]
    d = [get(base, "dynamo", "s_per_step"), get(head, "dynamo", "s_per_step")]
    return False, f"DIAGNOSTIC: eager s/step {e}, dynamo s/step {d}"
