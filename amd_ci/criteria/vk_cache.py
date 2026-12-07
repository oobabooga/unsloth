#!/usr/bin/env python3
"""Criteria (diagnostic): ggml-vulkan buffer cache vs sd-cli --max-vram on gfx1151. Pairs with probes/vk_cache_probe.py.

Reports, per arm, the peak GPU memory of the sd-cli process (VRAM + GTT on Linux, Dedicated + Shared on Windows), the
card-wide delta, s/step and output hashes, and the device's uma flag. The question: does cap_default (cache allowed)
peak above cap_reuse0 (GGML_VK_REUSE_BUFFERS=0) by more than the repeat spread? Informational: never a regression.
"""
from __future__ import annotations

import statistics

TITLE = "ggml-vulkan buffer cache vs --max-vram on gfx1151 (published Vulkan bundle)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "linux", "windows", "exclusive_gpu", "discrete_gpu"]


def _sh(obs: dict) -> dict:
    for name in ("base", "head"):
        s = (obs.get(name) or {}).get("shared")
        if s:
            return s
    return (obs or {}).get("shared") or {}


def _by_arm(sh: dict) -> dict:
    out: dict = {}
    for r in sh.get("runs") or []:
        out.setdefault(r.get("arm"), []).append(r)
    return out


def _cell(runs: list) -> dict:
    ok = [r for r in runs if r.get("rc") == 0]
    c = {"n": len(ok), "n_all": len(runs)}
    if not ok:
        return c
    for k in ("proc_sum", "proc_vram", "proc_gtt", "sys_sum"):
        vals = [(r.get("peak_mib") or {}).get(k) for r in ok]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if vals:
            c[k] = statistics.median(vals)
            c[k + "_range"] = (min(vals), max(vals))
    sps = [r["s_per_step"] for r in ok if isinstance(r.get("s_per_step"), (int, float))]
    if sps:
        c["sps"] = statistics.median(sps)
        c["sps_all"] = sps
    c["hashes"] = sorted({r.get("png_sha") for r in ok})
    c["uma"] = sorted({r.get("uma") for r in ok}, key = str)
    c["samples"] = min(r.get("samples") or 0 for r in ok)
    return c


def gates(obs: dict) -> list:
    sh = _sh(obs)
    arms = _by_arm(sh)
    runs = sh.get("runs") or []
    return [
        ("published Vulkan bundle sha256 matches the release", bool((sh.get("bundle_sha256") or {}).get("match")),
         str(sh.get("bundle_sha256"))),
        ("sd-cli --list-devices lists a Vulkan GPU", bool(sh.get("gpu_listed")),
         str((sh.get("list_devices") or {}).get("out", ""))[-300:]),
        ("every run exited 0", bool(runs) and all(r.get("rc") == 0 for r in runs),
         "; ".join(f"{r.get('arm')}_r{r.get('rep')}: rc {r.get('rc')}" for r in runs)),
        ("capped arms ran >= 3 times each", all(_cell(arms.get(a, []))["n"] >= 3 for a in ("cap_default", "cap_reuse0")),
         str({a: len(v) for a, v in arms.items()})),
        ("the sampler saw the process's GPU memory", bool(runs) and all(
            (r.get("peak_mib") or {}).get("proc_sum", 0) > 0 for r in runs if r.get("rc") == 0),
         str([(r.get("arm"), r.get("samples"), r.get("peak_mib")) for r in runs][:4])),
        ("the Vulkan device line (uma flag) was logged", bool(runs) and all(r.get("uma") is not None for r in runs),
         str(sorted({(r.get("vk_device"), r.get("uma")) for r in runs}, key = str))),
    ]


def _f(x, nd = 1):
    return "-" if x is None else f"{x:.{nd}f}"


def table(obs: dict) -> str:
    sh = _sh(obs)
    rows = [f"Platform {sh.get('platform')}, bundle {sh.get('asset')}, cap {sh.get('cap')} GiB", "",
            "| arm | n | proc peak MiB (median, range) | proc VRAM | proc GTT/shared | card delta MiB | s/step (runs) | "
            "png sha | uma | min samples |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, runs in _by_arm(sh).items():
        c = _cell(runs)
        rows.append(f"| {arm} | {c['n']}/{c['n_all']} | {_f(c.get('proc_sum'))} {c.get('proc_sum_range', '')} | "
                    f"{_f(c.get('proc_vram'))} | {_f(c.get('proc_gtt'))} | {_f(c.get('sys_sum'))} "
                    f"{c.get('sys_sum_range', '')} | {_f(c.get('sps'), 3)} {c.get('sps_all', '')} | "
                    f"{', '.join(map(str, c.get('hashes') or []))} | {c.get('uma')} | {c.get('samples')} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict):
    sh = _sh({"base": base, "head": head})
    arms = _by_arm(sh)
    d, z = _cell(arms.get("cap_default", [])), _cell(arms.get("cap_reuse0", []))
    if "proc_sum" not in d or "proc_sum" not in z:
        return False, "diagnostic: capped arms incomplete"
    spread = max(d["proc_sum_range"][1] - d["proc_sum_range"][0], z["proc_sum_range"][1] - z["proc_sum_range"][0])
    return False, (f"diagnostic: capped proc peak cache-allowed {d['proc_sum']:.1f} MiB vs GGML_VK_REUSE_BUFFERS=0 "
                   f"{z['proc_sum']:.1f} MiB (delta {d['proc_sum'] - z['proc_sum']:+.1f}, spread {spread:.1f}); "
                   f"uma {d.get('uma')}")
