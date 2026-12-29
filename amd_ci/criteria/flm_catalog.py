TITLE = "FastFlowLM: real install, catalog, reranking and upgrade"
MODE = "differential"
NEEDS = ["windows","linux","xdna2_inference"]
TAG = "qwen3-reranker:8b"
CTRL = "qwen3:0.6b"
def gates(obs):
    out = []
    for name in ("base","head","merge"):
        o = obs.get(name,{})
        out.append((name+" ran pinned CLI", bool(o.get("version")) and o.get("pin")=="v"+o["version"] and
                    o.get("count",0)>30 and CTRL in o.get("checkpoints",[]) and not o.get("_probe_rc"),
                    str({k:o.get(k) for k in ("version","pin","raw","count","validation","_probe_rc")})))
    base = obs.get("base",{})
    for name in ("head","merge"):
        o = obs.get(name,{})
        lost = sorted(set(base.get("checkpoints",[]))-set(o.get("checkpoints",[])))
        out.append((name+" preserves chat inventory",not lost,str(lost)))
        out.append((name+" validation unchanged or better",not base.get("validation",{}).get("ready") or
                    bool(o.get("validation",{}).get("ready")), str(o.get("validation"))))
    return out
def base_shows_defect(o):
    return o["pin"]=="v1.0.16" and TAG in o["direct"] and TAG in o["lemonade"] and "chat" in o["labels"]
def head_is_fixed(o):
    return (o["version"]=="1.0.17" and o["reused"] and o["kept"] and o["labels"]==["reranking"]
            and o["raw_rerank"]==[["reranking"]] and o["direct"]==o["lemonade"]==[CTRL]
            and TAG not in o["checkpoints"] and "gemma4-it:26b-a4b" in o["checkpoints"])
def table(obs):
    return "\n".join(f"{s}: "+str({k:o.get(k) for k in ("version","count","direct","lemonade","validation","reused","kept")}) for s,o in obs.items() if not s.startswith("_"))
