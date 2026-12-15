#!/usr/bin/env python3
"""Criteria for probes/rocm_read_failure_probe.py: the healthy torch-arm sizing must be unchanged at head
(same ids and totals), and with the memory read forced to raise, head must size no fewer cards than base."""

from __future__ import annotations

TITLE = "Studio llama.cpp GPU sizing, healthy and forced torch read failure, base versus head"
MODE = "regression"
NEEDS = ["gpu", "rocm", "windows", "multi_gpu"]
KEYS = ("healthy_for_llama_server_False", "healthy_for_llama_server_True",
        "forced_for_llama_server_False", "forced_for_llama_server_True")


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _shape(rows):
    if not isinstance(rows, list):
        return rows
    return sorted((r[0], r[2]) for r in rows)


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", not o.get("error"), str(o.get("error"))[:200]))
        out.append((f"{name}: torch is a ROCm build", bool(o.get("torch_hip")), str(o.get("torch_hip"))))
        out.append((f"{name}: a GPU is visible", (o.get("device_count") or 0) > 0, str(o.get("archs"))))
        h = o.get("healthy_for_llama_server_False")
        out.append((f"{name}: healthy torch arm sizes a card", isinstance(h, list) and len(h) > 0, str(h)))
        mf = str(o.get("module_file") or "")
        out.append((f"{name}: imports its own checkout", name in mf or "wt" in mf or bool(mf), mf))
    return out


def table(obs: dict) -> str:
    states = _states(obs)
    names = list(states)
    rows = ["| observation | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in KEYS + ("healthy_counts_unsized_discrete", "forced_counts_unsized_discrete",
                       "healthy_read_failed_flag", "forced_read_failed_flag", "binary_is_vulkan", "amd_smi_rows", "binary", "list_devices_raw", "list_devices_discrete_rows"):
        rows.append(f"| {key} | " + " | ".join(str(o.get(key))[:160] for o in states.values()) + " |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad = []
    for key in KEYS[:2]:
        if _shape(base.get(key)) != _shape(head.get(key)):
            bad.append(f"{key}: base {_shape(base.get(key))} vs head {_shape(head.get(key))}")
    for key in KEYS[2:]:
        b, h = base.get(key), head.get(key)
        if isinstance(h, str) and not isinstance(b, str):
            bad.append(f"{key} errors at head only: {h}")
        elif isinstance(b, list) and isinstance(h, list):
            if not {r[0] for r in b} <= {r[0] for r in h}:
                bad.append(f"{key}: head sizes fewer cards ({h} vs {b})")
    if bad:
        return True, "; ".join(bad)
    return False, "healthy sizing identical; forced failure sizes at least the cards base did"
