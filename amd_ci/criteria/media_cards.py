TITLE = "Media placement: native gfx1151 and a simulated uncovered first card"
MODE = "differential"
NEEDS = ["rocm", "gpu", "linux", "windows", "multi_gpu", "discrete_gpu", "integrated_gpu"]

def gates(obs):
    return [(n + " native device", o.get("arch") == "gfx1151" and o.get("native_sum") == 45
             and "pick" in o and o.get("native") is None, str(o.get("torch")))
            for n, o in obs.items() if not n.startswith("_")]

def base_shows_defect(o):
    return o["pick"] is None and o["image"] == o["video"] == "accepted"

def head_is_fixed(o):
    return o["pick"] == 1 and o.get("selected_sum") == 45 and all("gfx1102" in o[k] for k in ("image", "video"))

def table(obs):
    return "\n".join(["| state | real GPU | native sum | mixed pick | image | video |", "|---|---|---|---|---|---|"] +
        [f"| {n} | {o.get('arch')} | {o.get('native_sum')} | {o.get('pick')} | {o.get('image')} | {o.get('video')} |"
         for n, o in obs.items() if not n.startswith("_")])
