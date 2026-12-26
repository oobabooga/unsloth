import math

TITLE = "Five DAPO updates with GRPO exclusion on ROCm"
MODE = "regression"
NEEDS = ["gpu","rocm"]

def ok(v):
    return bool(v.get("gpu") and v.get("hip") and v.get("changed") and len(v["steps"])==5
                and all(math.isfinite(r["loss"]) and 0<r["grad_norm"]<1000 for r in v["steps"])
                and (v.get("weights") or all("frac_reward_zero_std_excluded" in r for r in v["steps"])))
def gates(obs):
    return [("base updates adapters with live weights",ok(obs["base"]),str(obs["base"].get("error","")))]
def table(obs):
    return "\n".join(f"{n}: {v.get('error') or v.get('steps')}" for n,v in obs.items() if not n.startswith("_"))
def head_is_worse(base,head):
    if not ok(head):
        return True,"head did not complete five weighted updates"
    return (any(abs(x["loss"]-y["loss"])>1e-3+0.05*abs(x["loss"]) for x,y in zip(base["steps"],head["steps"]))
            or sum(head["breaks"].values())>sum(base["breaks"].values()) or head["graphs"]>base["graphs"],
            "five losses and compile counters compared")
def state_is_fixed(name,v):
    return ok(v),"weighted updates"
