"""Informational: timing and rounding of both, one card, no other job in the Windows group."""
TITLE = "gfx1151 Windows: speed and rounding, bitsandbytes against Unsloth's kernels"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "exclusive_gpu", "nvidia"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", len(r) > 8, ", ".join(r))]
def head_is_worse(base, head):
    bad = [k for k, v in ((head or {}).get("runs") or {}).items() if "tail" in v]
    return bool(bad), "failed: " + ", ".join(bad)
