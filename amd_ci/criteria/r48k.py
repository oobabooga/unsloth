"""LoRA files of another model without PyTorch: base takes them, head refuses them; files made for the model draw the same bytes on both."""
TITLE = "LoRA files of another model, stable-diffusion.cpp without PyTorch, gfx1151 (Vulkan)"
MODE = "regression"
NEEDS = []
OWN = ("flux3_flux3_layers", "klein4b_klein_own_layers", "sdxl_sdxl_layers"); OTHER = ("flux3_flux2_klein_layers", "flux3_flux1_layers", "klein4b_xlabs_layers", "sdxl_sd15_layers")
def _p(o, w = "pictures"): return (o or {}).get(w) or {}
def gates(obs):
    out = []; b, h = obs.get("base") or {}, obs.get("head") or {}
    for s, o in (("base", b), ("head", h)): out.append((f"{s}: ran to the end", bool(o.get("done")) and not o.get("error") and not o.get("errors"), str(o.get("error") or o.get("errors"))[-600:]))
    for k in [k for k in OWN if k in _p(b)]: x, y = _p(b).get(k) or {}, _p(h).get(k) or {}; out.append((f"{k}: own LoRA changes the picture, same bytes on base and head", bool(x.get("sha")) and x.get("sha") == y.get("sha") and not x.get("is_plain"), f"{x} | {y} {_p(h, 'refused').get(k)}"))
    return out
def bug_shown(obs): return [k for k in OTHER if k in _p(obs)]
def head_is_worse(base, head):
    left = [k for k in OTHER if k in _p(base) and "another model" not in str(_p(head, "refused").get(k))]
    return bool(left), f"not refused on head: {left}; drawn on base: {bug_shown(base)}"
def table(obs):
    b, h = obs.get("base"), obs.get("head"); rows = ["| picture | base | head |", "|---|---|---|"]
    for k in dict.fromkeys([*_p(b), *_p(b, "refused"), *_p(h), *_p(h, "refused")]): rows.append(f"| {k} | {_p(b).get(k) or _p(b, 'refused').get(k)} | {_p(h).get(k) or _p(h, 'refused').get(k)} |")
    return "\n".join(rows)
