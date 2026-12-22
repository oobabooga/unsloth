"""Dry run: the H3 video attention bench completes on gfx1151."""
import json
KIND = "h3kb"; TITLE = "H3 video attention bench dry run (gfx1151)"; MODE = "differential"; NEEDS = ["gpu", "rocm"]
def d(o): return bool(((o or {}).get("arms") or {}).get("tri", {}).get("done"))
def gates(obs): return [("the bench ran to its end on base", d(obs.get("base")), str(((obs.get("base") or {}).get("arms") or {}).get("tri", {}).get("rc")))]
def base_shows_defect(base): return True, "dry run, no defect claimed"
def state_is_fixed(name, o): return d(o), str({k: v.get("rc") for k, v in ((o or {}).get("arms") or {}).items()})
def head_is_fixed(head): return state_is_fixed("head", head)
def table(obs): return json.dumps({s: {k: v.get("rc") for k, v in ((obs.get(s) or {}).get("arms") or {}).items()} for s in ("base", "head")})
