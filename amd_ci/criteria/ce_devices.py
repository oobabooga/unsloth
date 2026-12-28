TITLE="Cross entropy on real gfx1151 and simulated mixed targets"
MODE="differential"
NEEDS=["gpu","rocm","windows","multi_gpu","nvidia"]
def good(o):
    return (not o.get("error") and o.get("hip") and "gfx1151" in o["arch"]
        and o["cap"]==32 and len(o["real"])==10 and len(o["mixed"])==4
        and all(x["warps"]==[8 if x["n"]==4096 else 32] and x["norm"]>0
            and x["loss_error"]<1e-4 and x["grad_error"]<0.01 for x in o["real"]))
def gates(obs):
    out=[(name+" real CE forward/backward",bool(good(o)),str(o.get("error") or o.get("arch"))) for name,o in obs.items() if not name.startswith("_")]
    b,h=obs["base"].get("train",[]),obs["head"].get("train",[])
    out.append(("training executed",len(b)==len(h)==6,"2 vocabs x 3 modes"))
    for x,y in zip(b,h):
        if "error" not in x:
            out.append((str((x["n"],x["mode"])),y.get("delta",0)>0 and y["breaks"]<=x["breaks"] and y["graphs"]<=x["graphs"] and y["losses"]==x["losses"] and y["norms"]==x["norms"],str(y)))
    for a,z in zip(obs["base"].get("timings",[]),obs["head"].get("timings",[])):
        if "error" not in a:
            out.append((str((a["v"],a["mode"])),z.get("loss")==a["loss"] and z.get("norm")==a["norm"] and z["graphs"]<=a["graphs"],str(z)))
    return out
def table(obs):
    return "\n".join(f"{name}: real runs {len(o.get('real',[]))}; simulated [device, chunk, implicit, CDNA, restored] {o.get('mixed')}" for name,o in obs.items() if not name.startswith("_"))
def base_shows_defect(o):
    return any(i==1 and w==32 for i,w,*_ in o["mixed"])
def head_is_fixed(o):
    return (good(o) and len(o["timings"])==6 and all("error" not in z and z["breaks"]==0 and z["graphs"]==int(z["mode"]!="eager") and z["norm"]>0 for z in o["timings"])
        and o["mixed"]==[[i,(32,16)[i],(32,16)[i],bool(i),0] for i in (0,1,1,0)])
