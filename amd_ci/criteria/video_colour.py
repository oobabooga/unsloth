TITLE = "Native video frame colour and H3 control"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "linux", "mlx", "nvidia"]
def good(record):
    space, count, px = record
    return space == 1 and count == 8 and len(px) == 3 and all(abs(a-b) <= 4 for a,b in zip(px,[30,200,60]))
def gates(obs):
    return [(k, bool(v.get("hip")) and v["device"] == "cuda" and v["input"] == [60,200,30]
             and good(v["control"]) and v["standard"] == obs["base"]["standard"], str(v))
            for k,v in obs.items() if not k.startswith("_")]
def base_shows_defect(base):
    return base["native"][1] == 8 and not good(base["native"])
def head_is_fixed(head):
    return good(head["native"])
def table(obs):
    return "\n".join(f"{k}: {v}" for k,v in obs.items() if not k.startswith("_"))
