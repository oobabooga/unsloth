"""Informational: the 4-bit kernel, base against head."""
TITLE = "gfx1151 Windows: is the GPU always found at start"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return (o or {}).get("runs") or []
def gates(obs):
    r = runs(obs.get("head"))
    return [("runs happened", len(r) >= 8, str(len(r)))]
def head_is_worse(base, head):
    return any(v.get("rc") for v in runs(head)), "see observations"
