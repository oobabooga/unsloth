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
    return [("sweep ran with about 3.4 GB available", all(len(v.get("sweep") or {}) == 27 and all(x["avail"] < 5120 for x in v["sweep"].values()) for v in s.values()), "")]


def table(obs):
    out = ["| state | cell | HIP free | avail | carve free | cap free | load mode | fit target | rc | -ngl | placed MiB | backed MiB |", "|" + "---|" * 12]
    for k, v in _states(obs).items():
        for n, c in (v.get("cells") or {}).items():
            f = c.get("fitter") or {}
            b = _backed(c) if _ok(c) else None
            out.append(f"| {k} | {n} | {c.get('hip_free_mib')} | {c.get('avail_mib')} | {c.get('carve_free_mib')} | {c.get('cap_free_mib')} | {c.get('load_mode')} | {c.get('fit_target')} | {f.get('rc')} | {f.get('ngl')} | {_self(c)} | {b} |")
    for k, v in _states(obs).items():
        for n, x in (v.get("sweep") or {}).items():
            out.append(f"\n{k} {n}: {x}")
        if v.get("real_server"):
            out += ["", f"{k} real server: " + str({x: y for x, y in v["real_server"].items() if x != "log"})]
    return "\n".join(out)


def base_shows_defect(o):
    c = _cell(o, "held_4g")
    return (c.get("fitter") or {}).get("rc") == 0


def head_is_fixed(o):
    """A refusal is right only if no split at that context is accepted."""
    if (_cell(o, "held_4g").get("fitter") or {}).get("rc") == 0:
        return True
    return all(x["rc"] != 0 for n, x in o["sweep"].items() if n.startswith("c8192 "))
