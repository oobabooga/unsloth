"""MiniMax-H3 GGUF, Speed Max, native engine on Vulkan (diagnostic)."""
TITLE = "Speed Max on a device without SageAttention"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def _r(obs): return (obs.get("base") or {}).get("runs", [])
def gates(obs):
    r = {(x["arm"], x["mode"]): x for x in _r(obs)}; a, b = r.get(("A", "max"), {}), r.get(("B", "max"), {})
    return [("main asks for SageAttention and the engine refuses", "--sage-attn" in str(a.get("load")) and "SageAttention" in str(a.get("error")), str(a.get("error"))[:600]), ("the change renders and says flash", "error" not in b and (b.get("after") or {}).get("attention") == "flash", str(b)[:600])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["| side | mode | load | render s | after | error |", "|---|---|---|---|---|---|"] + [f"| {x['arm']} | {x['mode']} | {x.get('load')} | {x.get('render_s')} | {x.get('after')} {x.get('sha')} | {str(x.get('error', ''))[:400]} |".replace("\n", " ") for x in _r(obs)])
