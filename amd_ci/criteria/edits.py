TITLE="Optional line selection for a single retry after an ambiguous edit"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    return [(arm,len(obs[arm]["rows"])==12 and all(r["hint"]==(arm=="head") for r in obs[arm]["rows"]),"Expected active path") for arm in ("base","head")]
def table(obs):
    return str({arm:sum(r["result"]=="correct" for r in obs[arm]["rows"]) for arm in ("base","head")})
def head_is_worse(base,head):
    return False,"Diagnostic only"
