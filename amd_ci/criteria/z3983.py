TITLE = "Vendored FLA FP16 score range"
MODE = "differential"
NEEDS = ["gpu", "rocm", "linux", "windows", "nvidia"]
def gates(obs):
    return [(name, bool(o.get("hip")) and o.get("_probe_rc")==0 and len(o.get("cases",{}))==6 and len(o.get("rel",[]))==4, str(o)[:400]) for name,o in obs.items() if not name.startswith("_")]
def table(obs):
    return "\n".join(f"{name} {o.get('cases')} relative errors {o.get('rel')}" for name,o in obs.items() if not name.startswith("_"))
def base_shows_defect(o):
    return o["cases"]["torch.float16/0.125"]==[192,192,192] and all(v==[0,0,0] for k,v in o["cases"].items() if k!="torch.float16/0.125")
def head_is_fixed(o):
    return all(v==[0,0,0] for v in o["cases"].values()) and all(0<=v<.005 for v in o["rel"])
