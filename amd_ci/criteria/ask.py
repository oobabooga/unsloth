TITLE="Follow-up questions, default parity and interactive tool choice"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[a]["rows"] for a in ("base","head")]
    return [("Paired",len(b)==6 and len(h)==12,str(len(h))),("Default prompts",all(x["prompt_digest"]==y["prompt_digest"] for x,y in zip(b,h)),"Paired prompt hashes")]
def table(obs):
    return "Synthetic tasks, real greedy model, tool selection only."
def head_is_worse(base,head):
    return False,"Diagnostic only"
