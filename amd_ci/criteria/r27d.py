"""Informational: 3x3 convolutions of the image engine on the CPU, switch off and on."""
TITLE = "sd.cpp CPU convolutions on a 16-core Zen 5, Windows"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []


def gates(obs):
    b = obs.get("base") or {}
    return [("ran", sum(x == "DONE" for x in b.get("sum", [])) == 2 and not b.get("error"), str(b.get("error"))[-300:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("sum", []))
