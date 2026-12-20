TITLE="Local reasoning with checkpoint recovery"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[arm].get("rows",[]) for arm in ["base","head"]]
    return [("Paired",len(b)==len(h) and len(b) in (2,6),str(len(h))),
        ("Reasoning",all(r["has_thought"] for r in b+h),str(len(b+h))),
        ("Baseline budget",all(isinstance(r["budget"],int) and r["budget"]>0 for r in b),str([r["budget"] for r in b])),
        ("Natural",all(r["budget"] is None for r in h),str([r["budget"] for r in h])),
        ("Same input",all(x["usage"]["prompt_tokens"]==y["usage"]["prompt_tokens"] for x,y in zip(b,h)),"paired prompt lengths")]
def table(obs):
    return "Physical slot per ctx field. Checkpoint eligibility simulated. Actual GGUF first generation."
def head_is_worse(base,head):
    return False,"Diagnostic only"
