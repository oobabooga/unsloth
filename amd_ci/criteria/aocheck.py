"""The kernels with torchao's rounding equal torchao's own result."""
import json
KIND = "aocheck"; TITLE = "RDNA int8 kernels with torchao rounding (real H3 layers)"; MODE = "differential"; NEEDS = ["gpu", "rocm"]
def gates(obs): return [("the check ran", (obs.get("head") or {}).get("rc") == 0, str((obs.get("head") or {}).get("tail"))[-800:])]
def base_shows_defect(base): return True, "head-only check"
def state_is_fixed(name, o): return head_is_fixed(o)
def head_is_fixed(head):
    L = ((head.get("res") or {}).get("layers") or {}); v = [min(d["ao==eager"], d["ao==compiled"]) for r in L.values() for k, d in r.items() if k not in ("K", "N")]
    return bool(v) and min(v) == 1.0, str(v)
def table(obs): return "```\n" + json.dumps((obs.get("head") or {}).get("res"), indent = 1) + "\n```"
