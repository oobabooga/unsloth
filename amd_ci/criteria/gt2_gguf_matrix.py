#!/usr/bin/env python3
"""Criteria for probes/gt2_gguf_probe.py: unsloth main GGUF (gguf_packed) LoRA training + Studio GGUF journey on
gfx1151. An observation of main, not a change: the base state is skipped by design, so this is DIAGNOSTIC (the
report is the per-model table; nothing is compared). Gates: the head ran and its GPU was HIP."""

from __future__ import annotations

import json

TITLE = "GT2 G948: unsloth main GGUF LoRA training (gguf_packed) + Studio GGUF journey on gfx1151"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu", "exclusive_gpu"]


def _head(obs):
    return obs.get("head") or {}


def gates(obs):
    h = _head(obs)
    runs = h.get("runs") or {}
    out = [("head probe ran (runs recorded)", bool(runs), ", ".join(runs) or str(h)[:300])]
    if h.get("mode") == "core":
        v = ((runs.get("zoo_main") or {}).get("summary") or {}).get("versions") or {}
        out.append(("core venv torch is HIP and sees the GPU", bool(v.get("hip")) and bool(v.get("dev")), json.dumps(v)[:400]))
    return out


def head_is_worse(base, head):
    return False, "diagnostic observation of main (no base comparison); see the table"


def _cell_row(tag, c):
    a = (c.get("attempts") or [{}])[-1]
    r = a.get("result") or {}
    exp = r.get("export") or {}
    return (f"| {tag} | {c.get('model')} | {a.get('pattern')} | {r.get('ok')} | {r.get('stage')} | {r.get('loss_first3')} -> "
            f"{r.get('loss_last3')} | {r.get('s_per_step_median')} | {r.get('peak_vram_reserved_mib')} | {r.get('peak_host_rss_mib')} | "
            f"{str(r.get('generation'))[:50]!r} | {exp.get('ok')} | {str(r.get('error') or a.get('download_error') or '')[:200]} |")


def table(obs):
    h = _head(obs)
    runs = h.get("runs") or {}
    if h.get("mode") == "core":
        lines = ["| zoo | model | quant | ok | stage | loss first3 -> last3 | s/step | peak VRAM MiB | peak RSS MiB | generation | export | error |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, run in runs.items():
            for c in (run.get("summary") or {}).get("cells") or []:
                lines.append(_cell_row(tag, c))
        return "\n".join(lines)
    lines = ["| zoo | phase | losses | chat run LoRA | export | chat export | error |", "|---|---|---|---|---|---|---|"]
    for tag, run in runs.items():
        g = ((run.get("obs") or {}).get("cells") or {}).get("gguf") or {}
        ls = g.get("losses") or []
        lines.append(f"| {tag} | {g.get('phase')} | {ls[:3]} -> {ls[-3:]} | {str((g.get('chat_run_lora') or {}).get('reply'))[:60]!r} | "
                     f"{(g.get('export') or {}).get('ggufs')} | {str((g.get('chat_export_lora') or {}).get('reply'))[:60]!r} | "
                     f"{str(g.get('error') or (run.get('obs') or {}).get('studio_start_error') or '')[:200]} |")
    return "\n".join(lines)
