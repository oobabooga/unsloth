"""Head fails no backend test that current main passes, by name."""
TITLE = "Backend tests of the open cold start changes (CPU build of torch)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["linux"]


def _h(obs, k = "head"): return obs.get(k) or {}
def new(obs): return sorted(set(_h(obs).get("failed") or []) - set(_h(obs, "base").get("failed") or []))
def gates(obs): return [("both sides ended", bool(_h(obs).get("done") and _h(obs, "base").get("done")), ""), ("no test fails only with the changes", not new(obs), "; ".join(new(obs))[:1500])]
def table(obs): return "\n".join([f"- {k} `{l}`" for k in ("base", "head") for l in _h(obs, k).get("sum") or []] + [f"- head only `{x}`" for x in new(obs)] + [f"- base `{x}`" for x in (_h(obs, 'base').get('failed') or [])[:60]])
def base_shows_defect(base): return True
def head_is_fixed(head): return True
