TITLE = "Host placement on gfx1151, native and simulated discrete memory"
MODE = "differential"
NEEDS = ["rocm", "gpu"]

def gates(obs):
    return [(name,bool(o.get("hip") and o.get("_probe_rc")==0 and len(o.get("losses",[]))==3 and
                       o["cap"]["read_bytes"]>0 and o["native"]["read_bytes"]>0),
             str(o.get("losses",o.get("_probe_rc")))) for name,o in obs.items()]

def base_shows_defect(o):
    return o["discrete"]["disk_bytes"]==4<<20, str(o["discrete"])

def head_is_fixed(o):
    return (o["discrete"]["disk_bytes"]==0 and o["native"]["disk_bytes"]==4<<20,
            str(o["discrete"]))

def table(obs):
    return "\n".join(f'{name} {o.get("gpu")} losses {o.get("losses")} disk bytes '
                    + str([o.get(k,{}).get("disk_bytes") for k in ("native","discrete","cap")])
                    for name,o in obs.items())
