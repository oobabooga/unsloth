#!/usr/bin/env python3
"""Criteria (unslothai/unsloth#22933): with /opt/rocm unusable, base refuses Studio's vLLM engine;
head installs vLLM's bundled-ROCm build, serves a completion, and maps no HIP library from /opt/rocm.
Pairs with probes/vllm_rocm_engine_probe.py."""

from __future__ import annotations

TITLE = "Studio vLLM engine on a host without a usable /opt/rocm"
MODE = "differential"
NEEDS = ["rocm", "gpu", "linux"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    out = [("every state wrote an observation", all("lock" in v for v in st.values()),
            ", ".join(f"{n}: {v.get('error', '')[-200:] or 'ok'}" for n, v in st.items()))]
    out.append(("selection ran on the ROCm platform", all(v.get("gpu_platform") == "rocm" for v in st.values()),
                ", ".join(f"{n}={v.get('gpu_platform')}" for n, v in st.items())))
    return out


def table(obs: dict) -> str:
    rows = ["| state | host /opt/rocm | lock (host) | lock (hidden) | refused | install | torch | completion | HIP libs |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        libs = "; ".join(v.get("hip_libraries") or [])
        rows.append(f"| {n} | {v.get('host_rocm_version')} | {v.get('host_lock')} | {v.get('lock')} | "
                    f"{(v.get('reason') or '')[:120]} | {v.get('install_state')} {v.get('install_s')}s "
                    f"{(v.get('install_message') or '')[:160]} | {v.get('torch')} | {v.get('completion')!r} | {libs[:600]} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return bool(base.get("reason"))


def head_is_fixed(head: dict) -> bool:
    libs = head.get("hip_libraries") or []
    return (
        not head.get("reason")
        and head.get("lock") == "vllm-linux-rocm100"
        and head.get("install_state") == "success"
        and bool((head.get("completion") or "").strip())
        and bool(libs)
        and not any(p.startswith("/opt/rocm") for p in libs)
    )
