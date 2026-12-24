"""Informational: one pass 4-bit linear on Radeon."""
TITLE = "gfx1151 Windows: 4-bit training with the one pass forward"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "exclusive_gpu", "nvidia"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", len(r) == 10, ", ".join(r))]
def head_is_worse(base, head):
    bad = [k for k, v in ((head or {}).get("runs") or {}).items() if "tail" in v]
    return bool(bad), "failed: " + ", ".join(bad)
