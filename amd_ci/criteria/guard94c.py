"""The RAM check of llama-server with ROCm on Windows, off against on. Limits are in the probe."""
TITLE = "llama-server: the check of the free RAM before a chat is saved, with a ROCm card on Windows"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "windows", "discrete_gpu"]


def gates(obs):
    h = obs.get("head") or {}
    return [("all seven starts ran and the comparison is valid", len(h.get("runs") or []) == 7 and not (h.get("judge") or {"VOID": True})["VOID"], "")]


def base_shows_defect(s):
    return True, "all arms run in the head state"


def head_is_fixed(s):
    lim = (s.get("judge") or {}).get("LIMITS") or {}
    return bool(lim) and all(lim.values()), str(lim)


def state_is_fixed(name, s):
    return (True, "") if s.get("skip") else head_is_fixed(s)
