#!/usr/bin/env python3
"""Criteria for probes/h3v_linux_vk_probe.py: MiniMax-H3 video sd.cpp route on a Linux ROCm-torch host.

Defect (base = origin/main): Studio's H3 video route on Linux ROCm asks for ROCm; the pinned fork release ships no
ROCm bundle, so the upstream ROCm build installs, and an H3 render under a --max-vram cap the denoiser does not fit
fails on it (no adaptive token tiling).
Fixed (head = routing patch): the route asks for the fork's Vulkan build, which installs, and the same capped
render completes with non-blank frames.
Speed (uncapped sampling s/step, wall) and cross-state PSNR are reported in the table for the routing decision,
not gated here.
"""

from __future__ import annotations

TITLE = "MiniMax-H3 video on Linux gfx1151: upstream master-982 ROCm (Studio main) vs fork Vulkan ucfeb012 (patch)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "vulkan"]


def _rec(o: dict) -> dict:
    return ((o.get("install") or {}).get("install_record")) or {}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    want = {"base": "rocm", "head": "vulkan"}
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: ROCm torch on the GPU", bool(o.get("hip")) and bool(o.get("cuda_available")),
                    f"torch {o.get('torch')} hip {o.get('hip')} gpu {o.get('gpu')} {o.get('arch')}"))
        rt = o.get("route") or {}
        out.append((f"{name}: Studio's H3 route asked for {want[name]}",
                    rt.get("preferred_accelerator") == want[name], f"{rt} {o.get('route_error') or ''}"[:400]))
        rec = _rec(o)
        out.append((f"{name}: the {want[name]} build installed", rec.get("accelerator") == want[name],
                    f"{rec} {o.get('install_error') or ''}"[:400]))
        unc = (o.get("h3") or {}).get("uncapped_1") or {}
        out.append((f"{name}: H3 uncapped control rendered", unc.get("rc") == 0 and bool(unc.get("frames_sha")),
                    f"rc={unc.get('rc')} errors={unc.get('error_lines')} {o.get('h3_error') or ''}"[:400]))
    return out


def base_shows_defect(base: dict) -> tuple[bool, str]:
    cap = (base.get("h3") or {}).get("capped") or {}
    ok = cap.get("rc") not in (0, None) or (cap.get("rc") == 0 and not cap.get("frames_sha"))
    return ok, (f"upstream ROCm capped rc={cap.get('rc')} timed_out={cap.get('timed_out')} wall={cap.get('wall_s')} "
                f"errors={cap.get('error_lines')}")[:600]


def head_is_fixed(head: dict) -> tuple[bool, str]:
    h3 = head.get("h3") or {}
    cap = h3.get("capped") or {}
    ok = cap.get("rc") == 0 and bool(cap.get("frames_sha")) and float(cap.get("frames_std") or 0) > 3.0
    return ok, (f"fork Vulkan capped rc={cap.get('rc')} sha={cap.get('frames_sha')} retries={cap.get('tile_retries')} "
                f"vs uncapped={h3.get('capped_vs_uncapped')}")[:600]


def _med(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def table(obs: dict) -> str:
    rows = ["| state | build (repo, tag, accel) | run | rc | wall s | load s | te s | sampling s | s/step | vae s | "
            "peak VRAM+GTT delta MiB (vram / gtt) | tile retries | frames sha |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        rec = _rec(o)
        h3 = o.get("h3") or {}
        for tag in ("uncapped_1", "uncapped_2", "capped"):
            r = h3.get(tag) or {}
            rows.append(f"| {name} | {rec.get('repo')}, {rec.get('tag')}, {rec.get('accelerator')} | {tag} "
                        f"(--max-vram {r.get('max_vram')}) | {r.get('rc')} | {r.get('wall_s')} | {r.get('load_s')} | "
                        f"{r.get('te_s')} | {r.get('sampling_s')} | {r.get('s_per_step')} | {r.get('vae_s')} | "
                        f"{r.get('dev_peak_delta_mib')} ({r.get('vram_peak_delta_mib')} / {r.get('gtt_peak_delta_mib')})"
                        f" | {r.get('tile_retries')} | {r.get('frames_sha')} |")
    b, h = (obs.get("base") or {}).get("h3") or {}, (obs.get("head") or {}).get("h3") or {}

    def m(d, key):
        return _med([(d.get(t) or {}).get(key) for t in ("uncapped_1", "uncapped_2")
                     if (d.get(t) or {}).get("rc") == 0])

    for key in ("s_per_step", "sampling_s", "wall_s"):
        bm, hm = m(b, key), m(h, key)
        ratio = round(hm / bm, 4) if bm and hm else None
        rows.append(f"\nuncapped {key} median: base ROCm {bm}, head Vulkan {hm}, head/base {ratio}")
    for name, d in (("base", b), ("head", h)):
        rows.append(f"\n{name} A/A uncapped: {d.get('aa_uncapped')}; capped vs uncapped: {d.get('capped_vs_uncapped')}")
        if d.get("cross_state"):
            rows.append(f"\ncross-state (from {name}): {d.get('cross_state')}")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        rows.append(f"\n{name} install: {o.get('install')}"[:900])
        for k in ("route_error", "install_error", "h3_error", "probe_error"):
            if o.get(k):
                rows.append(f"\n{name} {k}: `{str(o[k])[:300]}`")
        c = (o.get("h3") or {}).get("capped") or {}
        if c.get("error_lines"):
            rows.append(f"\n{name} H3 capped errors: " + " / ".join(f"`{x[:200]}`" for x in c["error_lines"][-4:]))
        if c.get("tile_lines"):
            rows.append(f"\n{name} H3 capped tiling: " + " / ".join(f"`{x[:200]}`" for x in c["tile_lines"][:4]))
    return "\n".join(rows)
