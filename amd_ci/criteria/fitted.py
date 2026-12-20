TITLE="Greedy answers after checkpoint"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[a].get("rows",[]) for a in ("base","head")]
    return [("Paired",len(b)==len(h)==6,str(len(h))),("Checkpoints",all(r["compacted"] for r in b+h),str(len(b+h))),("Task retained",all(r["task"] for r in b+h),str(len(b+h)))]
def table(obs):
    return "Physical 2048 slot. Synthetic interrupted turn, real route, compaction and generation. Archive eligibility and storage simulated."
def head_is_worse(base,head):
    return False,"Diagnostic only"
