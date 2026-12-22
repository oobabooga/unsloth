"""Informational: sd.cpp CPU engine on Zen 5, pictures with both CPU libraries."""
TITLE = "sd.cpp CPU engine on a 16-core Zen 5"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []


def gates(obs): return [("ran", bool((obs.get("base") or {}).get("sum")) and not (obs.get("base") or {}).get("error"), str((obs.get("base") or {}).get("error"))[-300:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("sum", []))
