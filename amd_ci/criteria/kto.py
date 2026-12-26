import math
TITLE="KTO seeded training pairs on a tiny random Llama"
MODE="differential"
NEEDS=["rocm","gpu"]
def gates(obs):
    checks=[]
    for name in ("base","head","merge"):
        if name not in obs and name=="merge":
            continue
        o=obs.get(name) or {}
        ok=bool(o.get("hip") and o.get("device","").startswith("cuda") and o.get("rows")==128 and len(o.get("grad",[]))==len(o.get("loss",[]))==3 and max(o["grad"])>0 and all(math.isfinite(v) for v in o["grad"]+o["loss"]))
        checks.append((name+" trained on ROCm",ok,str(o.get("device"))))
    return checks
def base_shows_defect(o):
    return o["own"]==128 and not o["seeded"]
def head_is_fixed(o):
    return o["own"]<=6 and o["seeded"] and o["eval_ok"]
def table(obs):
    rows=["|state|trl|repeats|seeded|eval|loss|grad|breaks|","|---|---|---|---|---|---|---|---|"]
    for name in ("base","head","merge"):
        o=obs.get(name) or {}
        rows.append("|"+name+"|"+"|".join(str(o.get(k)) for k in ["trl","own","seeded","eval_ok","loss","grad","breaks"])+"|")
    return "\n".join(rows)
