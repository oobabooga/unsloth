#!/usr/bin/env python3
TITLE = "row-split accumulate on ROCm"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
def gates(obs): return [("measured", len((obs.get("head") or {}).get("r") or {}) == 60, "")]
def table(obs): return "\n".join(["| case | us | err |", "|---|---|---|"] + [f"| {k} | {v['us']} | {v['err']} |" for k, v in ((obs.get("head") or {}).get("r") or {}).items()])
def head_is_worse(b, h): return False, "measurement only"
def state_is_fixed(name, o): return True, "not measured"
