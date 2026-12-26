#!/usr/bin/env python3
TITLE = "FP4 LoRA training step, interleaved base / head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
def gates(obs):
    r = (obs.get("head") or {}).get("r") or []
    return [("every arm ran its own tree", len(r) == 16 and all(x["ok"] and isinstance(x["res"], dict) for x in r), str(len(r)))]
def table(obs): return "\n".join(["| arm | result |", "|---|---|"] + [f"| {x['arm']} | {x['res']} |" for x in (obs.get("head") or {}).get("r") or []])
def head_is_worse(b, h): return False, "measurement only"
def state_is_fixed(name, o): return True, "not measured"
