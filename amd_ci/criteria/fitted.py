TITLE="Long task recovery at physical 2048, 4096 and 8192"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[a].get("rows",[]) for a in ("base","head")]
    return [("Paired",len(b)==len(h)==30,str(len(h))),("Reset",all(r.get("compacted") for r in b+h),"60 expected"),("Recovered",all(r["task"] for r in h),"long tasks")]
def table(obs):
    return "Scripted cut through the Studio prompt builder, remote real decoder, all answers scored separately."
def head_is_worse(base,head):
    return False,"Diagnostic only"
