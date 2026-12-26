"""Injected decode failures must be answered at a smaller context by one server; the ordinary reply must not change."""
TITLE = "DiffusionGemma shim: ordinary chat and recovery from failed decodes, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "linux", "windows"]
def _st(obs): return {k: v for k, v in obs.items() if not k.startswith("_")}
def _t(p): return [x[0] for x in p]
def gates(obs):
    o = _st(obs); out = []
    for n in ("base", "head"):
        ok = o.get(n, {}).get("ok", {})
        out.append((f"{n}: ordinary replies", "error" not in ok and len(ok.get("q", [])) == 3 and all(t.strip() and "error" not in t.lower() for t in _t(ok["q"])), str(_t(ok.get("q", [])))[:200]))
        out.append((f"{n}: on the GPU", bool(ok.get("gpu_lines")), str(ok.get("gpu_lines"))[:200]))
        out.append((f"{n}: failures were injected", o.get(n, {}).get("inj", {}).get("injected", 0) > 0, ""))
    b, h = (o.get(n, {}).get("ok", {}).get("q") for n in ("base", "head"))
    out.append(("same ordinary text on both", bool(b and h) and _t(b) == _t(h), ""))
    return out
def table(obs):
    keys = ("load_s", "q", "after_cut", "long", "after_long", "spawns", "servers_at_once", "peak_mib", "left_mib", "left_procs", "error")
    rows = ["| state | arm | " + " | ".join(keys) + " |", "|---|" + "---|" * (len(keys) + 1)]
    for n, v in _st(obs).items():
        for arm in ("ok", "inj"):
            if arm in v: rows.append(f"| {n} | {arm} | " + " | ".join(str(v[arm].get(k, "")).replace("|", "/").replace("\n", " ")[:260] for k in keys) + " |")
    return "\n".join(rows)
def base_shows_defect(b): return any("ERR gen" in t or not t.strip() for t in _t(b["inj"]["q"]))
def head_is_fixed(h):
    i, o = h["inj"], h["ok"]
    good = lambda ts: all(t.strip() and "error" not in t.lower() for t in ts)
    return "error" not in i and good(_t(i["q"])) and good([i["after_cut"][0]]) and good(_t(i["after_long"])) and i["spawns"] == ["4096", "2048"] \
        and i["servers_at_once"] == 1 and o["servers_at_once"] == 1 and i["left_procs"] == o["left_procs"] == "0" and o["spawns"] == ["4096"] and good(_t(o["after_long"]))
