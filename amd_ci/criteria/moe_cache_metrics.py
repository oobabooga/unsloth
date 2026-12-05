#!/usr/bin/env python3
"""Criteria for probes/moe_cache_metrics_probe.py (unslothai/llama.cpp#259).

Defect (base = #268 alone): the MoE cache does decode lookups on the HIP device (exit log device
line > 0) but /metrics has no MoE cache counters. Fixed: /metrics hits > 0 with device lookups on,
equal to the host lookups control, same text, both servers exit 0.
"""

from __future__ import annotations

TITLE = "MoE cache /metrics counters with device lookups on HIP"
MODE = "differential"
NEEDS = ["rocm", "gpu", "linux", "multi_gpu", "discrete_gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _hits(run):
    return (run.get("metrics") or {}).get("moe_cache_hits_total", 0)


def gates(obs):
    st = _states(obs)
    out = [("every state built and probed", all(v.get("_probe_rc") == 0 and v.get("build_rc") == 0 for v in st.values()),
            ", ".join(f"{n}: rc={v.get('_probe_rc')} build={v.get('build_rc')}" for n, v in st.items()))]
    on = [(n, v.get("dev_on") or {}) for n, v in st.items()]
    out.append(("ROCm device used and device lookups ran (exit log device hits > 0)",
                bool(on) and all(r.get("rocm_buffer") and (r.get("device_log_hits") or 0) > 0 for _, r in on),
                ", ".join(f"{n}: rocm={r.get('rocm_buffer')} dev_hits={r.get('device_log_hits')} reason={r.get('host_reason')}" for n, r in on)))
    out.append(("every server came up", all((v.get(k) or {}).get("ready") for v in st.values() for k in ("dev_on", "dev_off")),
                ""))
    return out


def table(obs):
    rows = ["| state | lookups | /metrics hits / misses / bytes | request hits | exit log device line | exit |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for k in ("dev_on", "dev_off"):
            r = v.get(k) or {}
            m = r.get("metrics") or {}
            rows.append(f"| {n} | {k} | {m.get('moe_cache_hits_total')} / {m.get('moe_cache_misses_total')} / "
                        f"{m.get('moe_cache_uploaded_bytes_total')} | {[x.get('hits') for x in r.get('requests', [])]} | "
                        f"{r.get('device_log_line')} | {r.get('exit_code')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    on = base.get("dev_on") or {}
    return (on.get("device_log_hits") or 0) > 0 and _hits(on) == 0


def head_is_fixed(head):
    on, off = head.get("dev_on") or {}, head.get("dev_off") or {}
    same_text = [x.get("content") for x in on.get("requests", [])] == [x.get("content") for x in off.get("requests", [])]
    return (_hits(on) > 0 and _hits(on) == _hits(off) and same_text
            and on.get("exit_code") == 0 and off.get("exit_code") == 0)
