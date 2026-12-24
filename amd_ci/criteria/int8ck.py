"""Informational: LLM.int8 checkpoints, base against head."""
TITLE = "gfx1151: LLM.int8 checkpoints train"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "windows", "nvidia"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", len(r) == 1, ", ".join(r))]
def head_is_worse(base, head):
    return any(v.get("rc") for v in ((head or {}).get("runs") or {}).values()), "see observations"
