TITLE = "NSIS update routing with simulated non-admin status and recorded elevation request"
MODE = "differential"
NEEDS = ["windows"]
def gates(obs):
    return [(k, v.get("normal")=="written" and v.get("marked")==v.get("manual")=="denied",str(v.get("normal"))) for k,v in obs.items() if not k.startswith("_")]
def table(obs):
    return "\n".join(k+" "+str({n:v.get(n) for n in ("normal","protected","marked","manual")}) for k,v in obs.items() if not k.startswith("_"))
def base_shows_defect(v):
    return v["protected"]=="denied"
def head_is_fixed(v):
    return v["protected"]=="/UNSLOTHRELAUNCH /P /UPDATE /D=<dir>"
