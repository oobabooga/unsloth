"""Informational: ggml Vulkan scalar flash attention, with and without patch 0085."""
TITLE = "ggml Vulkan scalar flash attention on RDNA (wave32)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []


def gates(obs): return [("ran", bool((obs.get("base") or {}).get("e2e")) and not (obs.get("base") or {}).get("error"), str((obs.get("base") or {}).get("error"))[-300:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("e2e", []))
