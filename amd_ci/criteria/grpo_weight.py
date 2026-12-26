TITLE = "GRPO decimal reward groups on ROCm"
MODE = "differential"
NEEDS = ["gpu", "rocm"]

def gates(obs):
    return [(n, bool(s.get("hip") and s.get("_probe_rc")==0 and len(s.get("tests",[]))==18
             and all(t["gpu"] for t in s["tests"])), s.get("device","missing"))
            for n,s in obs.items() if not n.startswith("_")]

def table(obs):
    return "\n".join(f'{n} {s.get("device")} {s.get("tests")}' for n,s in obs.items() if not n.startswith("_"))

def base_shows_defect(s):
    return any(t["wrong_flat"]>0 and t["kept_err"]>1e-4 for t in s["tests"])

def head_is_fixed(s):
    return all(t["wrong_flat"]==0 and t["kept_err"]<1e-6 and t["excluded"]==0.5 for t in s["tests"])
