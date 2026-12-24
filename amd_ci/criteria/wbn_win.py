"""Windows without bitsandbytes: 8-bit loads and diffusers NF4 fail at the base and work at the head."""
import json
TITLE = "Windows 11 gfx1151: 4-bit, 8-bit and image models without bitsandbytes"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "xpu"]
def _r(o, k): return ((o or {}).get("runs") or {}).get(k) or {}
def _ok(o, k): return _r(o, k).get("rc") == 0 and (_r(o, k).get("r") or {}).get("ok") is True
def gates(obs):
    h, b = obs.get("head") or {}, obs.get("base") or {}
    inst = json.loads(h.get("installed") or "{}") if str(h.get("installed", "")).startswith("{") else {}
    return [("head venv read", bool(inst), str(h.get("installed"))[:300]), ("both states ran the 8-bit cell", bool(_r(h, "w8")) and bool(_r(b, "w8")), "")]
def base_shows_defect(o):
    return not (_ok(o, "w8") and _ok(o, "wd"))
def state_is_fixed(name, o):
    return _ok(o, "w8") and _ok(o, "wd") and all(_ok(o, k) for k in ("w4", "w4pre", "wlion", "wpaged", "wign") if _r(o, k))
def head_is_fixed(o): return state_is_fixed("head", o)
