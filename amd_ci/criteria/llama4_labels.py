TITLE = "Scout image labels in vision training"
MODE = "differential"
NEEDS = ["gpu", "rocm"]

def gates(obs):
    return [(name,v.get("gpu") and v.get("text")==4,str(v)) for name,v in obs.items() if not name.startswith("_")]

def table(obs):
    return "\n".join(f"{n}: {v}" for n,v in obs.items() if not n.startswith("_"))

def base_shows_defect(v):
    return v["markers"]==7 and abs(v["loss"]-v["expected"])>1e-4

def head_is_fixed(v):
    return v["markers"]==0 and abs(v["loss"]-v["expected"])<1e-5
