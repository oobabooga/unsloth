TITLE="Compare recovery layouts with the last request intact"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu"]
def gates(obs):
    rows=obs["head"].get("rows",[])
    return [("All samples",len(rows)==30 and len(obs["base"].get("rows",[]))==4,str(len(rows))),("Task",all(r["task"] and r["compacted"] for r in rows),"Complete question in each prompt")]
def table(obs):
    return "Head-only prompt diagnostics, not production behavior or evidence of model quality on other tasks."
def head_is_worse(base,head):
    return False,"Diagnostic only"
