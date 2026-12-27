TITLE = "Strata: real gfx1151 and simulated off-list KFD nodes"
MODE = "differential"
NEEDS = ["gpu","rocm","windows","multi_gpu"]

def gates(obs):
    return [(name, bool(o.get("local") and o.get("calc")==10 and "gfx1151" in o.get("arch","")
                  and o.get("platform")=="rocm" and o.get("visible") and "sim_0,1" in o), str(o)[:430])
            for name,o in obs.items()]

def base_shows_defect(o):
    return all(o[k] is None for k in ("real","picked","sim_apu","sim_0","sim_1","sim_0,1"))

def head_is_fixed(o):
    return (all(o[k] is None for k in ("real","picked","sim_1","sim_0,1")) and
            all("found gfx90c" in str(o[k]) for k in ("sim_apu","sim_0")))

def table(obs):
    return "\n".join(f"{s}: {o.get('arch')} real={o.get('real')} simulated APU={o.get('sim_apu')} masked={o.get('sim_0')}" for s,o in obs.items())
