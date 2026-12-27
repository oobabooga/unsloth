TITLE = "NPU lookup on Windows with a controlled boot clock"
MODE = "differential"
NEEDS = ["windows"]

def gates(obs):
    return [(name, o.get("os") == "Windows" and o.get("late") == [[1000], [42,42,42]],
             str(o.get("late"))) for name,o in obs.items() if not name.startswith("_")]

def base_shows_defect(o):
    return o["boot"] == [[],[None]] and not o.get("live_probe")

def head_is_fixed(o):
    return (o["boot"] == [[5],[42]] and o["retry"] == [[5,25],[42,None,42]]
            and o["missing"] == [[5,65],[None]*4] and (not o["supported"] or o.get("live_probe")))

def table(obs):
    return "\n".join(f"{k}: " + str({n:v for n,v in o.items() if not n.startswith("_")})
                     for k,o in obs.items() if not k.startswith("_"))
