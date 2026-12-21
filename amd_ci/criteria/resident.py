import statistics
TITLE='GPU process resident allocations at 2x scale on Radeon 8060S'
MODE='regression'
NEEDS=[]
def gates(obs):
    return [(name+" both appearances", {r["mode"] for r in o.get("readings",[])}=={"solid","liquid-3d"} and all(r["dpr"]==2 and r["settled"]["clients"] and "drm-resident-vram" in r["idle"] for r in o.get("readings",[])), str(len(o.get("readings",[])))) for name,o in obs.items() if not name.startswith("_")]
def head_is_worse(base,head):
    return any(r["compositor"]!="enabled" for r in head['readings']),"Hardware composition and dialog cycles only. Memory values are observations."
def table(obs):
    return "\n".join(str((k,mode,[(stage,round(statistics.median(r[stage]["drm-resident-vram"] for r in o['readings'] if r['mode']==mode),1)) for stage in ('idle','open0','close0','open1','close1','open2','close2','open3','close3','settled')])) for k,o in obs.items() if not k.startswith('_') for mode in ('solid','liquid-3d'))
