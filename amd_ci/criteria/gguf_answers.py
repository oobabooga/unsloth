MODE="regression"
TITLE="Answers following compaction"
NEEDS=["rocm","gpu"]
DIAGNOSTIC=True
def gates(obs):
    out=[]
    for name in ("base","head"):
        arm=obs.get(name,{})
        rows=arm.get("rows",[])
        gpu=arm.get("gpu",[])
        out.append((name+" GPU offload",any("offloaded" in s and "offloaded 0/" not in s for s in gpu),str(gpu)))
        out.append((name+" all answers measured",len(rows)==12 and all("hits" in r and "error" not in r for r in rows),str(len(rows))))
    return out
def table(obs):
    return "\n".join(name+" "+str([(r["task"],r["width"],r.get("hits"),r.get("prompt"),r.get("output")) for r in arm.get("rows",[])]) for name,arm in obs.items())
def head_is_worse(base,head):
    def score(o):return sum(r["hits"] for r in o["rows"])
    return score(head)<score(base),str([score(base),score(head)])
