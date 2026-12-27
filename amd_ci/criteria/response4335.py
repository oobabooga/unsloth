MODE="differential"
NEEDS=["gpu","rocm"]
TITLE="Response-only training: tokens receiving gradients after tool use"
def gates(obs):
    for name,o in obs.items():
        if name.startswith("_"):continue
        ok=(o.get("_probe_rc")==0 and o.get("hip") and "gfx1151" in o.get("arch","") and o.get("finite")
            and o.get("device","").startswith("cuda") and o.get("auto")=="Call<end>Final<end>" and o.get("auto_last")=="Final<end>")
        yield name,bool(ok),str({k:o.get(k) for k in ("arch","device","auto","manual","auto_last","manual_last")})
def base_shows_defect(o):
    return o.get("manual")==o.get("manual_last")=="Call<end>"
def head_is_fixed(o):
    return o.get("manual")==o["auto"] and o.get("manual_last")==o["auto_last"]
