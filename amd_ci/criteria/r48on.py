"""klein 4B without PyTorch: every plain picture must be the first plain picture, every picture of a LoRA the first one of it."""
TITLE = "The plain model after LoRAs, stable-diffusion.cpp, gfx1151 (Vulkan)"
MODE = "regression"
NEEDS = []
def _p(o): return (o or {}).get("pictures") or {}
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; p = _p(o); out.append((f"{s}: ran to the end without an error", bool(o.get("done")) and not o.get("error") and not o.get("errors"), str(o.get("error") or o.get("errors"))[-800:]))
        out.append((f"{s}: the LoRA changes the picture", p.get("02_A", {}).get("sha") not in (None, p.get("00_plain", {}).get("sha")), str(p.get("02_A"))))
    return out
def head_is_worse(base, head):
    bad = [f"{s} {k}: {x['to_first']}" for s, o in (("F16", base), ("Q4", head)) for k, x in _p(o).items() if x.get("to_first") and not x["to_first"]["same"]]
    return bool(bad), "; ".join(bad)[:1200] or "every picture has the bytes of the first of its kind"
def table(obs):
    rows = ["| file | picture | s | to the first of its kind |", "|---|---|---|---|"]
    for s, o in (("F16", obs.get("base")), ("Q4_K_M", obs.get("head"))): rows += [f"| {s} | {k} | {x['s']} | {x.get('to_first') or '-'} |" for k, x in _p(o).items()]
    return "\n".join(rows)
