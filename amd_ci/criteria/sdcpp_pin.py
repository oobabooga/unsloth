#!/usr/bin/env python3
"""Criteria for probes/sdcpp_pin_probe.py: Studio's sd.cpp pin, old (udcf9aa9, base) vs new (ucfeb012, head).

Defect (base): on the pinned fork release's Vulkan sd-cli, a MiniMax-H3 video render under a --max-vram cap that
the denoiser does not fit fails (no adaptive token tiling before #121 / #124).
Fixed (head): the same capped render completes (the new pin tiles), its frames are not blank, and Z-Image Turbo
renders on the new pin both through Studio's image route and on the Vulkan sd-cli.
Z-Image old vs new pixel identity is a cross-state fact, reported in the table (not a gate), and judged by the
caller.
"""

from __future__ import annotations

TITLE = "Studio sd.cpp pin udcf9aa9 -> ucfeb012 on gfx1151: Z-Image Turbo + MiniMax-H3 capped video (Vulkan)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "vulkan"]

_TAGS = {"base": "master-982-0518b34-udcf9aa9", "head": "master-982-0518b34-ucfeb012"}


def _vk_tag(o: dict):
    return ((o.get("installer") or {}).get("install_record") or {}).get("tag")


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: ROCm torch on the GPU", bool(o.get("hip")) and bool(o.get("cuda_available")),
                    f"torch {o.get('torch')} hip {o.get('hip')} gpu {o.get('gpu')} {o.get('arch')}"))
        out.append((f"{name}: pinned tag is the expected one", o.get("pinned_tag") == _TAGS[name],
                    str(o.get("pinned_tag"))))
        out.append((f"{name}: the pinned Vulkan bundle installed", _vk_tag(o) == _TAGS[name]
                    and ((o.get("installer") or {}).get("install_record") or {}).get("accelerator") == "vulkan",
                    f"{(o.get('installer') or {}).get('install_record')} {o.get('installer_error') or ''}"[:300]))
        h3 = o.get("h3") or {}
        unc = h3.get("uncapped") or {}
        out.append((f"{name}: H3 uncapped control rendered (the model runs on this build)",
                    unc.get("rc") == 0 and bool(unc.get("frames_sha")),
                    f"rc={unc.get('rc')} errors={unc.get('error_lines')} {o.get('h3_error') or ''}"[:400]))
    return out


def base_shows_defect(base: dict) -> tuple[bool, str]:
    cap = (base.get("h3") or {}).get("capped") or {}
    ok = cap.get("rc") not in (0, None) or (cap.get("rc") == 0 and not cap.get("frames_sha"))
    return ok, (f"capped rc={cap.get('rc')} timed_out={cap.get('timed_out')} wall={cap.get('wall_s')} "
                f"errors={cap.get('error_lines')}")[:600]


def head_is_fixed(head: dict) -> tuple[bool, str]:
    h3 = head.get("h3") or {}
    cap = h3.get("capped") or {}
    zs = head.get("zi_studio") or {}
    zv = head.get("zi_vk") or []
    zs_ok = float(((zs.get("image") or {}).get("std")) or 0) > 5.0
    zv_ok = bool(zv) and all(r.get("rc") == 0 and float((r.get("image") or {}).get("std") or 0) > 5.0 for r in zv)
    cap_ok = cap.get("rc") == 0 and bool(cap.get("frames_sha")) and float(h3.get("capped_std") or 0) > 3.0
    ok = cap_ok and zs_ok and zv_ok
    return ok, (f"h3 capped rc={cap.get('rc')} sha={cap.get('frames_sha')} retries={cap.get('tile_retries')} "
                f"vs uncapped={h3.get('capped_vs_uncapped')}; zi_studio ok={zs_ok}; zi_vk ok={zv_ok}")


def table(obs: dict) -> str:
    rows = ["| state | pin | Studio image route build (repo, tag, accel) | zi studio load s / render s / px | "
            "Vulkan bundle (asset) | zi vk render wall s / px (run 1, run 2) | Studio H3 video asks | "
            "H3 capped rc / wall s / tile retries | H3 uncapped rc / wall s | capped vs uncapped |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        zs = o.get("zi_studio") or {}
        ir = zs.get("install_record") or {}
        inst = o.get("installer") or {}
        vr = inst.get("install_record") or {}
        zv = o.get("zi_vk") or []
        h3 = o.get("h3") or {}
        c, u = h3.get("capped") or {}, h3.get("uncapped") or {}
        rows.append(
            f"| {name} | {o.get('pinned_tag')} | {ir.get('repo')}, {ir.get('tag')}, {ir.get('accelerator')} "
            f"| {zs.get('load_s')} / {zs.get('render_s')} / {(zs.get('image') or {}).get('px_sha')} "
            f"| {((inst.get('print_asset_vulkan') or {}).get('out') or [None])[0]} | " + ", ".join(f"{r.get('wall_s')} / {(r.get('image') or {}).get('px_sha')}"
                                                     for r in zv)
            + f" | {h3.get('studio_h3_video_accelerator')} | {c.get('rc')} / {c.get('wall_s')} / "
              f"{c.get('tile_retries')} | {u.get('rc')} / {u.get('wall_s')} | {h3.get('capped_vs_uncapped')} |")
    b, h = obs.get("base") or {}, obs.get("head") or {}

    def zpx(o, i):
        zv = o.get("zi_vk") or []
        return (zv[i].get("image") or {}).get("px_sha") if len(zv) > i else None

    rows.append(f"\nZ-Image Vulkan pixels old vs new identical: {zpx(b, 0) is not None and zpx(b, 0) == zpx(h, 0)} "
                f"(old {zpx(b, 0)}/{zpx(b, 1)}, new {zpx(h, 0)}/{zpx(h, 1)})")
    bs, hs = (b.get("zi_studio") or {}).get("image") or {}, (h.get("zi_studio") or {}).get("image") or {}
    rows.append(f"\nZ-Image Studio route pixels old vs new identical: "
                f"{bs.get('px_sha') is not None and bs.get('px_sha') == hs.get('px_sha')} "
                f"(old {bs.get('px_sha')}, new {hs.get('px_sha')})")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k in ("zi_studio_error", "installer_error", "zi_vk_error", "h3_error", "probe_error"):
            if o.get(k):
                rows.append(f"\n{name} {k}: `{str(o[k])[:300]}`")
        c = (o.get("h3") or {}).get("capped") or {}
        if c.get("error_lines"):
            rows.append(f"\n{name} H3 capped errors: " + " / ".join(f"`{x[:200]}`" for x in c["error_lines"][-4:]))
        if c.get("tile_lines"):
            rows.append(f"\n{name} H3 capped tiling: " + " / ".join(f"`{x[:200]}`" for x in c["tile_lines"][:4]))
    return "\n".join(rows)
