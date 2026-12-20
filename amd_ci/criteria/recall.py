TITLE="Optional memory with a local decoder"
MODE="regression"
NEEDS=["rocm","gpu"]
def gates(obs):
    b,h=[obs[arm].get("rows",[]) for arm in ("base","head")]
    return [("Paired",len(b)==len(h)==9,str(len(h))),
        ("Tiny enabled",all(x["bytes"]==0 for x in b[:3]) and all(0<x["bytes"]<=128 for x in h[:3]),"memory presence"),
        ("Disabled and normal controls",[(x["answer"],x["bytes"]) for x in b[3:]]==[(x["answer"],x["bytes"]) for x in h[3:]],"exact match")]
def table(obs):
    return "GGUF decoding on a 2048 slot, 2048 and 4096 prompt policies."
def head_is_worse(base,head):
    return any(b["exact"] and not h["exact"] for b,h in zip(base["rows"],head["rows"])),"lost correct answer"
