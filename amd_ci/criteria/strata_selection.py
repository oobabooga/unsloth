TITLE = "Strata Windows AMD selection: real ROCm smoke and simulated mixed adapter inventories"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "multi_gpu"]
def gpu(n):
    return [[n], ["--gpu", str(n)]]
def hip(n):
    return [[n], ["--set", f"HIP_VISIBLE_DEVICES={n}"]]
def gates(obs):
    return [(f"{n} ROCm", bool(o.get("hip") and o.get("sum")==28 and o.get("actual_ids")), str(o.get("device")))
            for n,o in obs.items() if not n.startswith("_")]
def controls(o):
    return all(o.get(k)==gpu(v) for k,v in dict(aligned=0,chosen=1,multiple=1,failed=0,masked=0).items())
def base_shows_defect(o):
    return controls(o) and all(o.get(k)==gpu(0) for k in ("swapped","reverse","missing"))
def head_is_fixed(o):
    return controls(o) and o.get("swapped")==o.get("missing")==hip(0) and o.get("reverse")==hip(1)
def table(obs):
    return "\n".join(f"{n}: {[(k,o.get(k)) for k in ('device','actual','actual_ids','swapped','reverse','missing','aligned','chosen','multiple','failed','masked')]}" for n,o in obs.items() if not n.startswith("_"))
