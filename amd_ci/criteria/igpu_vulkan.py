"""Judge igpu_vulkan_probe: with the HIP SDK present, base picks ROCm on this processor's Radeon, head Vulkan."""
TITLE = "sd.cpp build on a Windows PC whose Radeon is in the processor"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out += [
            (f"{n}: probe ran", not o.get("error"), str(o.get("error"))),
            (f"{n}: win32 ROCm torch", o.get("platform") == "win32" and bool(o.get("hip")), str(o.get("hip"))),
            (f"{n}: every Radeon integrated", bool(o.get("integrated")) and all(o["integrated"]), str(o.get("integrated"))),
            (f"{n}: no SDK picks Vulkan", o.get("pick_without_sdk") == "vulkan", str(o.get("pick_without_sdk"))),
            (f"{n}: forced picks ROCm", o.get("pick_forced") == "rocm", str(o.get("pick_forced"))),
            (f"{n}: ROCm archive has libraries", sum((o.get("libs_rocm") or {}).values()) > 5e8, str(len(o.get("libs_rocm") or {}))),
        ]
    return out


def _left(o):
    return sorted(set(o.get("libs_rocm") or {}) & set(o.get("libs_after") or {}))


def table(obs):
    rows = ["| state | GPU | pick with SDK | DLL MB ROCm | DLL MB after Vulkan | old DLLs left | record | list-devices |", "|---|---|---|---|---|---|---|---|"]
    for n, o in _states(obs).items():
        mb = lambda k: round(sum((o.get(k) or {}).values()) / 1e6)
        rows.append(f"| {n} | {o.get('name')} | {o.get('pick_with_sdk')} | {mb('libs_rocm')} | {mb('libs_after')} | {len(_left(o))} | {o.get('record')} | rc {o.get('list_rc')} {str(o.get('list_devices'))[-160:]!r} |")
    return "\n".join(rows)


def base_shows_defect(b):
    return b.get("pick_with_sdk") == "rocm" and bool(_left(b))


def head_is_fixed(h):
    return (h.get("pick_with_sdk") == "vulkan" and not _left(h) and bool(h.get("libs_after"))
            and h.get("record") == "vulkan" and h.get("list_rc") == 0 and "vulkan" in str(h.get("list_devices")).lower())
