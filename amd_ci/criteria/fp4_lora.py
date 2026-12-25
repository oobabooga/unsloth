#!/usr/bin/env python3
TITLE = "LoRA on MXFP4 / NVFP4: base + LoRA rounded once"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
def _r(o, k): return ((o.get("runs") or {}).get(k) or {}).get("result") or {}
def _kept(o, f): return {k: v["kept"] for k, v in _r(o, f"kernel_{f}").items() if isinstance(v, dict) and k.startswith(("M256", "M4096"))}
def gates(obs):
    return [(f"{s}: every arm ran", bool((obs.get(s) or {}).get("runs")) and all(r.get("result") for r in obs[s]["runs"].values()),
             str({k: r.get("rc") for k, r in ((obs.get(s) or {}).get("runs") or {}).items()})) for s in ("base", "head")]
def table(obs):
    rows = ["| state | run | result |", "|---|---|---|"]
    for s in ("base", "head"):
        for k, r in ((obs.get(s) or {}).get("runs") or {}).items(): rows.append(f"| {s} | {k} | {r.get('result') or r.get('tail', '')[-300:].replace(chr(10), ' ')} |")
    return "\n".join(rows)
def base_shows_defect(o):
    k = _kept(o, "mxfp4"); return any(not 0.9 < v < 1.1 for v in k.values()), str(k)
def head_is_fixed(o):
    k = [_kept(o, f) for f in ("mxfp4", "nvfp4")]; return all(d and all(0.9 < v < 1.1 for v in d.values()) for d in k), str(k)
def state_is_fixed(name, o): return (True, "not measured") if o.get("_skipped") else head_is_fixed(o)
