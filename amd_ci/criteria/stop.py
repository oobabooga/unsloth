TITLE = "Tiny Qwen3 SFT stop rows"
MODE = "differential"
NEEDS = ["rocm","gpu"]

def gates(obs):
    results = []
    for k,v in obs.items():
        if k.startswith("_"): continue
        cases = v.get("cases", {})
        results.append((k+" ROCm", bool(v.get("hip")) and v.get("device","").startswith("cuda") and len(cases)==4,str(v.get("device"))))
        for key,c in cases.items():
            ref = obs["base"].get("cases",{}).get(key,{})
            good = c["same"] and c["metrics"][0][1] > 0 and (c["prob"] > .5 if c["trained"] else c["prob"] <= 1/24+1e-6)
            results.append((k+key, good and len(ref.get("metrics", []))==5 and all(abs(a-b)<1e-4 for x,y in zip(c["metrics"],ref["metrics"]) for a,b in zip(x,y)),str(c["prob"])))
    return results

def base_shows_defect(base):
    return all(not c["warnings"] for c in base["cases"].values())

def head_is_fixed(head):
    for messages,peers in zip(head["frozen"],[23,22,0]*2,strict=True):
        if not peers and messages or peers and not any(f"same as {peers} others" in m for m in messages): return False
    if not any("'lm_head': [41, 42]" in msg for msg in head["answer"]): return False
    if head["masked"] != [1,1,1]: return False
    if head['prepared'] != [[41,1],[41,1],[5,0],[41,1]]: return False
    if not any("'model.embed_tokens': [3]" in w and "'lm_head': [41, 42]" in w for w in head["kept"]):
        return False
    if head["bias"]["15"] or not any("'embed_out': [41]" in w for w in head["bias"]["-15"]):
        return False
    return all(not c["warnings"] if c["trained"] else len(c["warnings"])==1 and c["advice"] in c["warnings"][0] for c in head["cases"].values())

def table(obs):
    return "\n".join(["|State|Tied, trained|Warnings|P(stop)|","|---|---|---|---|"] +
        [f"|{k}|{n}|{len(c['warnings'])}|{c['prob']}|" for k,v in obs.items() if not k.startswith("_") for n,c in v.get("cases",{}).items()])
