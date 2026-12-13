#!/usr/bin/env python3
"""Criteria (diagnostic): unslothai/unsloth#22854 growing chat on Windows HIP under 32 GB-class RAM pressure.

Pairs with probes/i22854_chat_grow_probe.py. base = v0.1.933's llama-server argv (no RAM copy of the experts,
--cache-ram 8192), head = v0.1.934's (Windows HIP copies the routed experts into RAM, --cache-ram 3598).
Informational: reports per-turn re-processed tokens, prefill time and paging; no pass/fail on speed.
"""

from __future__ import annotations

TITLE = "#22854 growing chat: v0.1.933 vs v0.1.934 llama-server argv under RAM pressure (Windows HIP)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "discrete_gpu"]


def _states(obs: dict):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for n, v in _states(obs).items():
        out.append((f"{n}: server ready", bool(v.get("ready")), f"load {v.get('load_s')} s, error {v.get('error')}"))
        out.append((f"{n}: >= 4 turns", len(v.get("turns") or []) >= 4, f"{len(v.get('turns') or [])} turns"))
        out.append((f"{n}: VRAM ballast held", "READY" in str(v.get("vram_ballast")), str(v.get("vram_ballast"))[-120:]))
        out.append((f"{n}: host ballast held", "READY" in str(v.get("host_ballast")), str(v.get("host_ballast"))[-120:]))
    return out


def table(obs: dict) -> str:
    rows = ["| state | turn | ctx tok | prompt_n | cache_n | prompt s | wall s | tg tok/s | WS MiB | private MiB | avail MiB | pages input | max pagefile % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for t in v.get("turns") or []:
            p, s, f = t.get("proc") or {}, t.get("sys") or {}, t.get("perf") or {}
            rows.append("| %s | %s | %s | %s | %s | %.1f | %s | %.1f | %s | %s | %s | %s | %s |" % (
                n, t["turn"], t.get("ctx_tokens"), t.get("prompt_n"), t.get("cache_n"), (t.get("prompt_ms") or 0) / 1000,
                t.get("wall"), t.get("tg_tps") or 0, p.get("ws_mib", p.get("VmRSS")), p.get("private_mib", p.get("RssAnon")),
                s.get("avail_mib"), round(f.get("pages_input", 0)), f.get("max_pf_pct")))
        rows.append("")
        rows.append(f"{n}: load {v.get('load_s')} s, device memory from RAM {v.get('device_memory_from_ram')}, host target {v.get('host_target_avail_mib')} MiB, "
                    f"after load {v.get('after_load')}, side {v.get('side')}")
        for l in (v.get("load_log") or [])[:12]:
            rows.append(f"    {l}")
        rows.append("")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return False


def head_is_fixed(head: dict) -> bool:
    return True
