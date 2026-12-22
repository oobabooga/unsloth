"""With RAM held, does llama.cpp's own fitter stay inside what RAM, carve-out and the WDDM cap back?"""
TITLE = "Paged Windows ROCm APU load: fitter placement against backed memory"
MODE = "differential"
NEEDS = ["gpu", "windows", "nvidia", "multi_gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _cell(o, n):
    return (o.get("cells") or {}).get(n) or {}


def _backed(c):
    return min(c["avail_mib"] + c["carve_free_mib"], c["cap_free_mib"])


def _self(c):
    """MiB llama.cpp itself projects on the device for the parameters its fitter chose."""
    return (c.get("fitter") or {}).get("placed_mib")


def _ok(c):
    return not c.get("error") and _self(c) is not None and None not in (c.get("avail_mib"), c.get("carve_free_mib"), c.get("cap_free_mib"))


def gates(obs):
    s = _states(obs)
    held = {k: _cell(v, "held") for k, v in s.items()}
    fit = lambda c: (c.get("fitter") or {})
    return [
        ("every state is a win32 APU", all(v.get("platform") == "win32" and v.get("unified_ids") == [0] for v in s.values()), ""),
        ("every held cell read memory and ran the fitter", all(not c.get("error") and fit(c).get("rc") is not None and None not in (c.get("avail_mib"), c.get("carve_free_mib"), c.get("cap_free_mib")) for c in held.values()), str({k: (c.get("error"), fit(c).get("rc")) for k, c in held.items()})),
        ("RAM really held at each level", all(_cell(v, n).get("avail_mib", 10**9) <= g * 1024 + 1024 for v in s.values() for n, g in (("held", 36), ("held_24g", 24), ("held_12g", 12), ("held_6g", 6), ("held_4g", 4))), str({k: [_cell(v, n).get("avail_mib") for n in ("held", "held_24g", "held_12g", "held_6g", "held_4g")] for k, v in s.items()})),
        ("the load is paged", all(c.get("load_mode") == "mmap" for c in held.values()), str({k: c.get("load_mode") for k, c in held.items()})),
    ]


def table(obs):
    out = ["| state | cell | HIP free | avail | carve free | cap free | load mode | fit target | rc | -ngl | placed MiB | backed MiB |", "|" + "---|" * 12]
    for k, v in _states(obs).items():
        for n, c in (v.get("cells") or {}).items():
            f = c.get("fitter") or {}
            b = _backed(c) if _ok(c) else None
            out.append(f"| {k} | {n} | {c.get('hip_free_mib')} | {c.get('avail_mib')} | {c.get('carve_free_mib')} | {c.get('cap_free_mib')} | {c.get('load_mode')} | {c.get('fit_target')} | {f.get('rc')} | {f.get('ngl')} | {_self(c)} | {b} |")
    for k, v in _states(obs).items():
        if v.get("real_server"):
            out += ["", f"{k} real server: " + str({x: y for x, y in v["real_server"].items() if x != "log"})]
    return "\n".join(out)


def base_shows_defect(o):
    c = _cell(o, "held")
    return _ok(c) and _self(c) > _backed(c)


LEVELS = [("held", 36), ("held_24g", 24), ("held_12g", 12), ("held_6g", 6), ("held_4g", 4)]


def head_is_fixed(o):
    """Inside backed memory at every level; a refusal counts against it unless it does not fit by llama.cpp's own count."""
    for n, _ in LEVELS:
        for m in (n, n + "_small"):
            c = _cell(o, m)
            if not (_ok(c) and c["fitter"].get("rc") == 0 and 0 <= _self(c) <= _backed(c)):
                return False
    return True
