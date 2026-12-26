MODE = "differential"
NEEDS = ["rocm","gpu"]

def gates(obs):
    return [(name, bool(o.get("hip") and o.get("control",{}).get("scores")==[1,0]
                  and o["control"]["delta"][0]>0>o["control"]["delta"][1]),str(o.get("control")))
            for name,o in obs.items() if name in ("base","head","merge")]

def base_shows_defect(o):
    return all(o[k]["scores"]==[0,1] and o[k]["delta"][0]<0<o[k]["delta"][1] for k in ("mixed","tex"))

def head_is_fixed(o):
    return all(o[k]==o["control"] for k in ("mixed","tex"))

def table(obs):
    return "\n".join(["| State | Device | Mixed | TeX | Decimal |","|---|---|---|---|---|"]+
                     [f"| {k} | {o.get('device')} | {o.get('mixed')} | {o.get('tex')} | {o.get('control')} |"
                      for k,o in obs.items() if k in ("base","head","merge")])
