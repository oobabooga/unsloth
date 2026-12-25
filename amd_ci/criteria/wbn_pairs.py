"""The first model trains after a second one was loaded, with the losses it has alone: main fails, the fix does not."""
TITLE = "gfx1151 Linux: two models in one process, Transformers 4.57.6"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return {(r["A"], r["B"]): r.get("res") or {} for r in (o or {}).get("runs") or []}
def bad(o):
    R = runs(o); return {f"{a} then {b}": (r.get("error") or f"losses {r.get('loss')} against {R.get((a, 'none'), {}).get('loss')} alone")[:160] for (a, b), r in R.items() if b != "none" and (not r.get("ok") or r.get("loss") != R.get((a, "none"), {}).get("loss"))}
def gates(obs): return [(f"{s}: every first model trains alone, 9 runs", len(runs(obs.get(s))) == 9 and all(r.get("ok") for (a, b), r in runs(obs.get(s)).items() if b == "none"), str([(k, r.get("ok")) for k, r in runs(obs.get(s)).items()])) for s in ("base", "head")]
def base_shows_defect(o): return bool(bad(o)), f"main: {bad(o)}"
def head_is_fixed(o): return not bad(o), f"with the fix: {bad(o)}"
