TITLE="Checkpoint compatibility before managed engine launch"
MODE="differential"
NEEDS=["rocm","gpu"]
blocked=["tabbyapi/"+q for q in ("bitsandbytes","compressed-tensors","fp8")]
stack=[e+"/"+q for e in ("sglang","vllm") for q in ("exl3"," ExL3 ")]
controls={"tabbyapi/exl3":"exl3","tabbyapi/None":"safetensors","sglang/None":"plain","vllm/None":"plain"}
def gates(obs):
    return [(s+" GPU and all cases",bool(v.get("hip") and v.get("gpu") and len(v.get("cases",{}))==11),str(v.get("gpu"))) for s,v in obs.items() if s in ("base","head")]
def base_shows_defect(o):
    c=o["cases"]
    return o["resident"] and all(c[k]=="safetensors" for k in blocked) and all(c[k].strip().lower()=="exl3" for k in stack) and all(c[k]==v for k,v in controls.items())
def head_is_fixed(o):
    c=o["cases"]
    return o["resident"] and all("ExLlamaV3 loads" in c[k] and k.split("/")[1].upper() in c[k] for k in blocked) and all("cannot load EXL3" in c[k] for k in stack) and all(c[k]==v for k,v in controls.items())
def table(obs):
    return "\n".join(f"{k} {v.get('gpu')} resident={v.get('resident')} {v.get('cases')}" for k,v in obs.items())
