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
    return [("about 3.4 GB available", all(_cell(v, "held_4g").get("avail_mib", 9999) < 5120 for v in s.values()), ""),
            ("head ran both real loads", all(set(v.get("real") or {}) == {"typed", "auto"} for k, v in s.items() if k == "head"), "")]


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
        for n, x in (v.get("real") or {}).items():
            out += ["", f"{k} real {n}: " + str({a: b for a, b in x.items() if a != "log"})]
    return "\n".join(out)


def base_shows_defect(o):
    """Main plans more on the device than the RAM, carve-out and WDDM cap back."""
    c = _cell(o, "held_4g")
    return _ok(c) and _self(c) > _backed(c)


def head_is_fixed(o):
    """At 8192 the typed load is refused; Studio's own context comes up at 4096 and answers."""
    r = o.get("real") or {}
    auto, typed = r.get("auto") or {}, r.get("typed") or {}
    return (
        [x["c"] for x in auto.get("spawned", [])] == ["8192", "4096"]
        and auto.get("loaded") is True
        and (auto.get("completion") or {}).get("status") == 200
        and not auto.get("watchdog")
        and {x["c"] for x in typed.get("spawned", [])} == {"8192"}
    )
