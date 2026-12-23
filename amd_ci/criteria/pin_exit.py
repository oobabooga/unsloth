"""Informational: the backend tests of the cold start changes on Windows, base and head."""
TITLE = "CPU: background pin, does the process end (Windows)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["windows", "nvidia", "discrete_gpu"]


def _h(obs, k = "head"): return obs.get(k) or {}
def gates(obs): return [("both sides ended", bool(_h(obs).get("done") and _h(obs, "base").get("done")), "")]
def table(obs): return "\n".join(f"- {k} `{l}`" for k in ("base", "head") for l in _h(obs, k).get("sum") or [])
def base_shows_defect(base): return True
def head_is_fixed(head): return True
