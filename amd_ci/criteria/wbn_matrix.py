"""Informational: numbers of the real package and of Unsloth's own kernels on one card."""
TITLE = "Windows 11 gfx1151: bitsandbytes against Unsloth's own kernels"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "nvidia", "xpu"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", bool(r), ", ".join(r))]
def head_is_worse(base, head):
    bad = [k for k, v in ((head or {}).get("runs") or {}).items() if v.get("rc") != 0]
    return bool(bad), "failed: " + ", ".join(bad)
