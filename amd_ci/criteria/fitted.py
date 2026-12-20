TITLE="Task recovery and memory lookup in a physical 2048 slot"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[a].get("rows",[]) for a in ("base","head")]
    return [("Paired",len(b)==len(h)==8,str(len(h))),("Reset",all(r.get("compacted") for r in b[:6]+h[:6]),"12 expected"),("Recovered",all(r["task"] for r in h[:6]),"long tasks")]
def table(obs):
    return "Synthetic cut, real route, compaction, and decoder. Memory probes use a read-only dispatcher and a maximum of three requests."
def head_is_worse(base,head):
    return False,"Diagnostic only"
