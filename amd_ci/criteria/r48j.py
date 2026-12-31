"""Fast SDXL files: the first noise step on main and with the change; SDXL Base must not change."""
TITLE = "Fast SDXL files from full noise, gfx1151"
MODE = "regression"
NEEDS = []
FAST = ("light1", "light2", "light4", "realvis", "dreamturbo", "base_lora4", "folder")
def _p(o): return (o or {}).get("pictures") or {}
def _first(o, name): return [x["timesteps"][0] for k, x in _p(o).items() if k.startswith(name + "_p") and x.get("timesteps")]
def gates(obs):
    out = []
    for s in ("base", "head"): o = obs.get(s) or {}; out.append((f"{s}: ran to the end without an error", bool(o.get("done")) and not o.get("error") and not o.get("errors"), str(o.get("error") or o.get("errors"))[-800:]))
    cells = [c for c in FAST if _first(obs.get("base"), c)]
    out.append(("main starts below full noise", bool(cells) and all(max(_first(obs["base"], c)) < 995 for c in cells), str({c: _first(obs.get("base"), c)[:1] for c in cells}))); return out
def head_is_worse(base, head):
    bad = [f"{c} starts at {_first(head, c)}" for c in FAST if _first(base, c) and (not _first(head, c) or min(_first(head, c)) < 995)]
    bad += [f"{k}: changed, must not" for k, x in _p(base).items() if k.startswith(("base_p", "base_again", "user_")) and _p(head).get(k, {}).get("sha") != x["sha"]]
    return bool(bad), "; ".join(bad)[:1200] or "every fast file starts at 999, SDXL Base draws the same bytes"
def table(obs):
    rows = ["| picture | steps, guidance | main: timesteps, std, s | change: timesteps, std, s | same bytes |", "|---|---|---|---|---|"]; b, h = _p(obs.get("base")), _p(obs.get("head")); c = lambda x: f"{[round(t) for t in x['timesteps']][:8]}, {x['std']}, {x['s']}" if x else "-"
    for k in dict.fromkeys([*b, *h]): x = h.get(k) or b.get(k); rows.append(f"| {k} | {x['steps']}, {x['guidance']} | {c(b.get(k))} | {c(h.get(k))} | {bool(b.get(k) and h.get(k) and b[k]['sha'] == h[k]['sha'])} |")
    return "\n".join(rows)
