"""Inpaint and Extend on the native engine: main and the change, the same seeds, the pictures attached for a look."""
TITLE = "Inpaint and Extend with stable-diffusion.cpp, gfx1151 (Vulkan)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); bad = [f"{x['arm']}: {x['error']}"[:300] for x in q if x.get("error")] + [f"{x['arm']} {k}: {v['error']}"[:300] for x in q for k, v in x["pics"].items() if v.get("error")]
    return [("ran to the end", bool(h.get("done")) and not h.get("error"), str(h.get("error"))), ("every arm made its pictures", bool(q) and not bad and all(x["pics"] for x in q), str(bad)[:900]), ("main cuts at the mask", any(v.get("ring_changed") == 0 for x in q if x["arm"] == "main" for k, v in x["pics"].items() if "extend" not in k), "changed pixels in the strip outside the mask on main")]
def head_is_worse(base, head):
    why = [f"{k}: {v['far_changed']} changed pixels outside" for x in _runs({"head": head}) if x["arm"] == "change" for k, v in x["pics"].items() if v.get("far_changed")]
    return bool(why), "; ".join(why)[:900] or "nothing changed outside the strip"
def table(obs):
    return "\n".join(["| arm | picture | s | size | changed beyond the strip | changed in the strip |", "|---|---|---|---|---|---|"] + [f"| {x['arm']} | {k} | {v.get('s')} | {v.get('size')} | {v.get('far_changed')} | {v.get('ring_changed')} | {str(v.get('error') or '')[:120]}" for x in _runs(obs) for k, v in x["pics"].items()])
