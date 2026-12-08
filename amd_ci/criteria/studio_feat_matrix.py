#!/usr/bin/env python3
"""Criteria: Studio training features on AMD (GGUF LoRA + chat + LoRA GGUF export, INT8 GGUF base, offload Auto,
SSD offload, FP8 LoRA base, GPU detection). Informational: the head (current main) is the only state run; each
cell is classified PASS / CLEAN_REFUSAL / FAIL in the table. Gates only check that the harness reached the GPU
through a running Studio."""
from __future__ import annotations

import math

TITLE = "Studio features on AMD (main): GGUF training, INT8 base, offload Auto, SSD offload, FP8"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def _finite(xs):
    return [x for x in xs or [] if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]


def classify(rec: dict) -> tuple[str, str]:
    if not isinstance(rec, dict):
        return "MISSING", ""
    if "exception" in rec:
        return "HARNESS", rec["exception"][:200]
    ph = rec.get("phase")
    if ph == "completed":
        n = len(_finite(rec.get("losses")))
        return ("PASS" if n else "FAIL"), f"{n} finite losses, {rec.get('seconds')} s"
    if ph in ("not_run",):
        return "N/A", rec.get("why", "")[:200]
    msg = str(rec.get("error") or rec.get("message") or rec.get("start") or "")
    tb = "Traceback (most recent call last)" in msg
    if ph == "start_refused" and not tb:
        return "CLEAN_REFUSAL", msg[:240]
    if ph == "error" and msg and not tb and len(msg) < 1200:
        return "REFUSED_AT_LOAD", msg[:240]
    return "FAIL", f"phase={ph} {msg[:240]}"


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    return [
        ("head torch is ROCm and sees the GPU", bool(env.get("hip")) and bool(env.get("available")),
         f"hip={env.get('hip')} name={env.get('name')} arch={env.get('arch')}"),
        ("Studio started and signed in", not h.get("studio_start_error") and "system" in h,
         str(h.get("studio_start_error"))[:200]),
    ]


def head_is_worse(base: dict, head: dict):
    cells = (head or {}).get("cells") or {}
    return False, "; ".join(f"{k}: {classify(v)[0]}" for k, v in cells.items()) or "no cells ran"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    rows = ["| cell | result | evidence |", "|---|---|---|"]
    for k, v in (h.get("cells") or {}).items():
        res, ev = classify(v)
        rows.append(f"| {k} | {res} | {ev.replace('|', '/')} |")
    g = h.get("cells", {}).get("gguf") or {}
    for c in ("chat_base", "chat_run_lora", "chat_export_lora"):
        r = g.get(c)
        if isinstance(r, dict):
            rows.append(f"| gguf {c} | {'answer' if r.get('has_answer') else 'no answer'} | "
                        f"rocm_used={r.get('rocm_used')} vulkan_seen={r.get('vulkan_seen')} "
                        f"{str(r.get('reply'))[:80].replace('|', '/')} |")
    ex = g.get("export")
    if isinstance(ex, dict):
        rows.append(f"| gguf export LoRA GGUF | {ex.get('status', {}).get('last_op_status')} | "
                    f"{', '.join(x.split('/')[-1].split(chr(92))[-1] for x in ex.get('ggufs') or [])[:200]} |")
    sysi = h.get("system") or {}
    rows.append("")
    rows.append(f"GPU: torch `{env.get('name')}` `{env.get('arch')}` {env.get('total_gb')} GB, "
                f"Studio backend `{sysi.get('device_backend') if isinstance(sysi, dict) else sysi}`; "
                f"UI ready: {h.get('ui_ready')} {str(h.get('ui_error') or '')[:160]}")
    return "\n".join(rows)
