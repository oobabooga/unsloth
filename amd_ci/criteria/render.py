TITLE="Repeated Studio dialogs on Solid and framed Glass"
MODE="regression"
NEEDS=[]
def gates(obs):
    return [(name+" both modes",len(o.get("modes",{}))==2,o.get("renderer","missing")) for name,o in obs.items() if not name.startswith("_")]
def correct(o):
    return all(len(r["cycles"])==9 and all(c[1:]==[True,True,0] for c in r["cycles"]) and not r["errors"] for r in o["modes"].values())
def head_is_worse(base,head):
    return not correct(head), "18 complete dialog cycles per build" if correct(head) and correct(base) else "inspect each dialog cycle"
def table(obs):
    return "\n".join(str((n,o.get("renderer"),o.get("compositor"),o.get("raster"),correct(o))) for n,o in obs.items() if not n.startswith("_"))
