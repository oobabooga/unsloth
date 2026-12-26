MODE = "differential"
TITLE = "LoRA decode after a same-rank PEFT swap"
NEEDS = ["gpu","rocm"]

def gates(obs):
    result = []
    for name, o in obs.items():
        if name.startswith("_"):
            continue
        rows = o.get("rows", [])
        ok = bool(o.get("hip")) and o.get("_probe_rc",0)==0 and len(rows)==4 and all(
            r["device"].startswith("cuda") and r["loaded"] and r["changed"] and r["finite"] for r in rows)
        result.append((name+" exercised the GPU and replaced both matrices",ok,str(o.get("peft"))))
    return result

def base_shows_defect(o):
    return any(r["stale"] and not r["matches"] for r in o["rows"])

def head_is_fixed(o):
    return all(r["matches"] and r["stable"] and not r["stale"] for r in o["rows"])

def table(obs):
    return "\n".join(["| State | Loader | Dtype | Stable addresses | Fresh output |","|---|---|---|---|---|"]+
        [f"| {name} | {r['loader']} | {r['dtype']} | {r['stable']} | {r['matches']} |"
         for name,o in obs.items() if not name.startswith("_") for r in o.get("rows",[])])
