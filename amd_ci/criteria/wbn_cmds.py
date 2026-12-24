"""Informational: the command file has to print PASS four times in a venv without bitsandbytes."""
TITLE = "Windows 11 gfx1151: fresh venv without bitsandbytes, 4-bit, 8-bit, adamw_8bit, GGUF"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "nvidia", "xpu"]
def gates(obs):
    h = obs.get("head") or {}
    return [("bitsandbytes absent", bool(h.get("bnb_absent")), str(h.get("bnb_absent"))), ("four runs", len(h.get("runs") or {}) == 4, "")]
def head_is_worse(base, head):
    bad = [k for k, v in ((head or {}).get("runs") or {}).items() if not (v.get("line") or "").startswith("PASS")]
    return bool(bad), "failed: " + ", ".join(bad)
