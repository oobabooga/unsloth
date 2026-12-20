TITLE="Gemma retained-history answers, single inference arm"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    h=obs.get("head",{})
    rows=h.get("rows",[])
    gpu=h.get("gpu",[])
    return [("ROCm visible on both checks",all("ROCm0" in obs.get(name,{}).get("devices","") for name in ("base","head")),str(h.get("devices"))),
        ("model offload",any("offloaded" in l and "offloaded 0/" not in l or "ROCm0" in l and "model buffer" in l for l in gpu),str(gpu)),
        ("all cases, no thinking",len(rows)==h.get("inputs")==obs.get("base",{}).get("inputs") and all("answer" in r and r["reasoning_chars"]==0 and 0<r["output"]<=144 for r in rows),str(len(rows)))]
def table(obs):
    return "Single inference arm. Use obs_head.json for all responses and usage."
def head_is_worse(base,head):
    return False,"Device preflight only on base. No regression claim."
