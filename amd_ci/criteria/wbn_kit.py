"""Informational: every line of the check list has to run."""
TITLE = "Windows 11 gfx1151: 4-bit, 8-bit and optimizers without bitsandbytes, with and without Triton"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "nvidia", "xpu"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", len(r) == 10, ", ".join(r))]
def head_is_worse(base, head):
    bad = [k for k, v in ((head or {}).get("runs") or {}).items() if "tail" in v]
    return bool(bad), "failed: " + ", ".join(bad)
