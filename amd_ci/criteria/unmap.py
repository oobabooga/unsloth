"""Informational: cost of a file mapping against plain reads on Windows, CPU only."""
TITLE = "CPU: mapped checkpoint against plain reads (Windows)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["windows"]


def _h(obs, k = "head"): return obs.get(k) or {}
def gates(obs): return [("both sides ended", bool(_h(obs).get("done") and _h(obs, "base").get("done")), "")]
def table(obs): return "\n".join(f"- {k} `{l}`" for k in ("base", "head") for l in _h(obs, k).get("sum") or [])
def base_shows_defect(base): return True
def head_is_fixed(head): return True
