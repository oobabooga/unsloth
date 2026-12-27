# SPDX-License-Identifier: AGPL-3.0-or-later
TITLE = "GRPO entropy after a fully excluded micro-batch"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]
DTYPES = ["torch.float32", "torch.float16", "torch.bfloat16"]

def gates(obs):
    return [(s, bool(o.get("hip") and o.get("own_tree") and all(o.get(d) and o[d][2] for d in DTYPES)), str(o.get("device"))) for s,o in obs.items() if not s.startswith("_")]

def table(obs):
    return "\n".join(f"{s}: {d} {o.get(d)}" for s,o in obs.items() if not s.startswith("_") for d in DTYPES)

def base_shows_defect(o):
    return all(abs(o[d][0]-1.8)<1e-6 and o[d][1]==0 and o[d][3]==[[0.,0.]]*3 for d in DTYPES)

def head_is_fixed(o):
    def ok(h,c,gpu,g,reset):
        return h==1 and c==.015 and reset and g[0]==[0.,0.] and g[2][1]==0 and all(abs(x+.005)<1e-5 for x in g[1]+g[2][:1])
    return all(ok(*o[d]) for d in DTYPES)
