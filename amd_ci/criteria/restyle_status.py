MODE = "differential"
TITLE = "Restyle readiness with CPU and Vulkan servers"
NEEDS = ["gpu", "vulkan", "nvidia", "windows", "multi_gpu", "mlx"]

def rows(obs):
    return [(s,o) for s,o in obs.items() if not s.startswith("_")]

def gates(obs):
    out = []
    for state,o in rows(obs):
        for kind,marker in [("cpu","CPU\t"),("vulkan","Vulkan0\t")]:
            r = o.get(kind,{})
            out.append((state+" "+kind,r.get("rc")==0 and marker in r.get("listing",""),str(r)))
    return out

def base_shows_defect(o):
    return o["cpu"]["ready"] and o["vulkan"]["ready"]

def head_is_fixed(o):
    return (not o["cpu"]["ready"] and o["cpu"]["missing"] == ["engine"] and
            "only the CPU" in o["cpu"]["reason"] and o["vulkan"]["ready"])

def table(obs):
    return "\n".join(f"{s}: CPU ready={o.get('cpu',{}).get('ready')}, Vulkan ready={o.get('vulkan',{}).get('ready')}" for s,o in rows(obs))
