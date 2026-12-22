"""Informational: seconds spent importing Python packages before the first image / video load."""
TITLE = "CPU: import cost of the first image / video load"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["windows", "nvidia", "discrete_gpu"]


def _h(obs): return obs.get("head") or {}
def gates(obs): return [("the script ended", bool(_h(obs).get("done")), str(_h(obs).get("rc")))]
def table(obs): return "\n".join("- `" + l + "`" for l in _h(obs).get("sum") or [])
def base_shows_defect(base): return True
def head_is_fixed(head): return True
