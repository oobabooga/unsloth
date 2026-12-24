"""Informational: expert LoRA made in bf16 against float32, 4-bit against 8-bit AdamW, on this AMD card."""
TITLE = "Expert LoRA adapters: created in bf16 against float32; 4-bit against 8-bit AdamW (small MoEs, gfx1151)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def gates(obs):
    h = obs.get("head") or {}
    return [("the head ran", h.get("rc") == 0, f"rc={h.get('rc')} {str(h.get('log_tail'))[-500:] if h.get('rc') else ''}"), ("six optimizer runs finished", sum(l.startswith("OPT ") for l in h.get("lines") or ()) == 6, ""), ("both models compared", sum(l.startswith("COMPARE") for l in h.get("lines") or ()) == 2, "")]


def head_is_worse(base, head):
    return False, "see the table"


def table(obs):
    return chr(10).join(["| line |", "|---|"] + [f"| {l[:900].replace('|', '/')} |" for l in (obs.get("head") or {}).get("lines") or ()])
