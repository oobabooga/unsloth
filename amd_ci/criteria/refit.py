TITLE="Studio post-tool answer on Qwen3.5 0.8B"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[arm].get("rows",[]) for arm in ["base","head"]]
    return [("Full and partial loads",len(b)==len(h)==4,str(len(h))),
        ("One tool and receipt",all(r["called"]==["web_search"] and r["retained"] for r in b+h),str(len(b+h))),
        ("Control",all(r["status"]==200 and r["with_tools"] for r in b[:2]+h[:2]),str(h[:2])),
        ("Overflow reproduced",all(r["prompt"]>=2048 and r["status"]==400 for r in b[2:]),str(b[2:])),
        ("Recovered",all(r["status"]==200 and "luther" in (r.get("answer") or "").lower() for r in h[2:]),str(h[2:]))]
def table(obs):
    return "Replay of an injected complete search and 45 audit lines. Actual template, tokenizer and final decode."
def head_is_worse(base,head):
    return False,"Read diagnostic gates."
