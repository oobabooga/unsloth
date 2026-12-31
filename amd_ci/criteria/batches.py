import math
TITLE = "Epoch shuffle and checkpoint resume on two logical shards"
MODE = "differential"
NEEDS = ["rocm", "gpu", "multi_gpu"]

def gates(obs):
    return [(name+" completed 48 GPU updates", bool(o.get("hip") and o.get("steps")==48 and
             len(o.get("grads",[]))==48 and all(math.isfinite(g) and g>0 for g in o["grads"])),
             str(o.get("steps"))) for name,o in obs.items() if name in ("base","head","merge")]

def base_shows_defect(o):
    return o.get("rows")==o.get("skip")==[True,False,False]*2

def head_is_fixed(o):
    return o.get("rows")==o.get("skip")==[True]*6

def table(obs):
    return "\n".join(f"{k}: full {o.get('rows')}, resumed {o.get('skip')}, GPU steps {o.get('steps')}" for k,o in obs.items() if k in ("base","head","merge"))
