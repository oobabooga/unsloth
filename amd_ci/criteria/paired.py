import statistics
MODE = "regression"
TITLE = "Tiny Llama BF16 LoRA decode on Radeon"
NEEDS = ["gpu","rocm","exclusive_gpu"]
def gates(obs):
    rows = obs["head"].get("runs",[])
    return [("complete A/A and ABBA",len(rows)==15 and all(r.get("casts",0)>0 and not r.get("_wrong_tree") and not r.get("_origin_check_failed") and r["_probe_rc"]==0 for r in rows), str(len(rows)))]
def head_is_worse(base,head):
    rows = head["runs"][3:]
    if len(set(r["tokens_sha"] for r in rows)) != 1:
        return True,"greedy outputs changed"
    metrics = {}
    for k in ["prefill_tok_s","ttft_ms","decode_tok_s","peak_mem_gb"]:
        a,b = [statistics.median(r[k] for r in rows if r["_state"]==s) for s in ["base","head"]]
        metrics[k] = (a,b)
    return any((a-b if k.endswith("tok_s") else b-a)>a*.05 for k,(a,b) in metrics.items()), str(metrics)
def table(obs):
    return "\n".join([str((r["_state"],r.get("sha"),r.get("casts"),r.get("decode_tok_s"))) for r in obs["head"].get("runs",[])])
