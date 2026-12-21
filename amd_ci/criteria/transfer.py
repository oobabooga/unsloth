TITLE="Single-retry edits and recovery of corrected evidence"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["gpu","rocm"]
def gates(obs):
    out=[]
    for arm in ("base","head"):
        rows=obs[arm]["rows"]
        out.extend([(arm+" edit feedback",sum("hint" in r and r["hint"]==(arm=="head") for r in rows)==12,"12 retries"),(arm+" compacted",sum(bool(r.get("compacted")) for r in rows)==12,"12 resets"),(arm+" GPU loaded",any("offloaded" in s for s in obs[arm]["gpu"]),"llama-server")])
    return out
def table(obs):
    return str({arm:[sum(r.get("result")=="correct" for r in obs[arm]["rows"]),sum(bool(r.get("correct")) for r in obs[arm]["rows"])] for arm in ("base","head")})
def head_is_worse(base,head):
    return False,"Diagnostic only"
