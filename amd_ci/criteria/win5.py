"""Informational: Q4_K kernel choice on Zen 5, Windows."""
TITLE = "sd.cpp CPU: tiled against repacked Q4_K on Zen 5, Windows, cl.exe"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []


def gates(obs): b = obs.get("base") or {}; return [("ran", bool(b.get("renders")) and not b.get("error"), str(b.get("error"))[-300:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): b = obs.get("base") or {}; return "\n".join(str(x) for x in [b.get("cpu"), b.get("pick"), *b.get("ops", []), *b.get("renders", [])])
