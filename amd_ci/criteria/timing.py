TITLE="Exclusive Gemma 4 E2B prompt replay"
MODE="regression"
DIAGNOSTIC=True
NEEDS=["rocm","gpu","exclusive_gpu"]
def gates(obs):
    h=obs.get("head",{})
    rows=h.get("rows",[])
    return [("22 measured requests",len(rows)==22,str(len(rows))),
        ("GPU",any("offloaded 36/36" in l for l in h.get("gpu",[])),str(h.get("gpu"))),
        ("identical control input",len({r["prompt_hash"] for r in rows if r["kind"]=="control"})==1,"control"),
        ("changed input",len({r["prompt_hash"] for r in rows if r["kind"]=="reset"})==2,"reset"),
        ("tokens",all(r["predicted_n"]==64 and r["prompt_n"]+64<=4096 for r in rows),"64 each")]
def table(obs):return "See obs_head.json for the paired measurements"
def head_is_worse(base,head):return False,"Diagnostic"
