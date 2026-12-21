TITLE = "Portable resume and layer-major trainer eligibility"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "nvidia"]

def gates(obs):
    return [(k, bool(v.get("local") and v.get("hip") and v.get("installed") and v.get("hooks")
                     and v.get("device","").startswith("cuda") and v.get("before",1) is None
                     and "after" in v and "blocker" in v), str(v))
            for k,v in obs.items() if not k.startswith("_")]

def base_shows_defect(v):
    return v["after"] == "_save_optimizer_and_scheduler" and v["blocker"] == "an instance-level _save_optimizer_and_scheduler wrapper"

def head_is_fixed(v):
    return v["after"] is None and v["blocker"] is None and v["other"] == "_prepare_inputs"

def table(obs):
    return "\n".join(f"{k} {v}" for k,v in obs.items() if not k.startswith("_"))
