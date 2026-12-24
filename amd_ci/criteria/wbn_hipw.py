"""Informational: the 4-bit kernel, base against head."""
TITLE = "gfx1151 Windows: 4-bit kernel and compiled training memory"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return ((o or {}).get("hip") or {}).get("runs") or {}
def gates(obs):
    r = runs(obs.get("head"))
    return [("runs happened", len(r) >= 8, ", ".join(r))]
def head_is_worse(base, head):
    return any(v.get("rc") for v in runs(head).values()), "see observations"
