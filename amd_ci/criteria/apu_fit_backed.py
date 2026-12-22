"""Does the emitted margin keep the fitter inside memory that exists behind the HIP reading?"""
TITLE = "Paged Windows ROCm APU --fit-target against backed memory"
MODE = "differential"
NEEDS = ["gpu", "windows", "nvidia", "multi_gpu"]


def _fill(o):
    f = (o.get("emit_plain") or {}).get("flags") or []
    return o["hip_mib"][0] - int(f[-1]) if f and isinstance(o.get("hip_mib"), list) else None


def _backed(o):
    a, c = o.get("avail_mib"), o.get("carve_free_mib")
    return a + c if isinstance(a, int) and isinstance(c, int) else None


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    s = _states(obs)
    return [
        ("every state read HIP", all(isinstance(v.get("hip_mib"), list) for v in s.values()), str({k: v.get("hip_mib") for k, v in s.items()})),
        ("every state is a win32 APU", all(v.get("platform") == "win32" and v.get("unified_ids") == [0] for v in s.values()), ""),
        ("RAM and WDDM carve-out readable", all(_backed(v) is not None for v in s.values()), str({k: (v.get("avail_mib"), v.get("carve_free_mib")) for k, v in s.items()})),
    ]


def table(obs):
    out = ["| state | HIP free | avail | carve free | WDDM cap free | flags | fill | backed | managed | two | vulkan | user |", "|" + "---|" * 12]
    g = lambda v, k: (v.get(k) or {}).get("flags")
    for k, v in _states(obs).items():
        out.append(f"| {k} | {v.get('hip_mib')} | {v.get('avail_mib')} | {v.get('carve_free_mib')} | {v.get('shared_cap_free_mib')} | {g(v,'emit_plain')} | {_fill(v)} | {_backed(v)} | {g(v,'emit_managed')} | {g(v,'emit_two')} | {g(v,'emit_vulkan')} | {g(v,'emit_user')} |")
    return "\n".join(out)


def base_shows_defect(o):
    f, b = _fill(o), _backed(o)
    return f is not None and b is not None and f > b


def head_is_fixed(o):
    f, b = _fill(o), _backed(o)
    return f is not None and b is not None and 0 < f <= b
