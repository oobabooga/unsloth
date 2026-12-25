"""Informational: LLM.int8 checkpoints, base against head."""
TITLE = "gfx1151: training speed with one compile guard option on and off"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]
def gates(obs):
    r = (obs.get("head") or {}).get("runs") or {}
    return [("runs happened", len(r) == 2, ", ".join(r))]
def head_is_worse(base, head):
    return any(v.get("rc") for v in ((head or {}).get("runs") or {}).values()), "see observations"
