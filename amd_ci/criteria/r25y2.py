"""Measurement: small card plans, decode buffers per tile, prompt encoder on the card against the processor and a 32-bit reference."""
import importlib.util
from pathlib import Path
_s = importlib.util.spec_from_file_location("r25y", Path(__file__).with_name("r25y.py")); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
TITLE = "Windows, Radeon through Vulkan: small cards, tiles, prompt encoder accuracy"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs): h = obs.get("head") or {}; return [("head ran", bool(h.get("te_mean")) and not h.get("error"), str(h.get("error") or h.get("te_lpips_error"))[-600:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    h = obs.get("head") or {}
    return _m.table(obs) + "\n\nTE LPIPS mean, max: " + str(h.get("te_mean")) + "\n\n" + "\n".join(str(x) for x in h.get("cli", []) if x["tag"].startswith("tile"))
