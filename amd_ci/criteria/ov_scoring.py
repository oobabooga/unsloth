"""Rows longer than max_seq_length must give the gradient they give when they fit."""
import json, re
TITLE = "Gradient of rows longer than max_seq_length"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu"]
SCORED = ("online_dpo", "xpo", "nash_md", "gkd", "ppo", "grpo", "rloo", "gold", "distillation", "sdft", "sdpo", "gmpo", "bco", "reward")
def _rel(state):
    out = {}
    for tag, c in state.get("cells", {}).items():
        if tag.startswith(("old_", "new_", "gc_")):
            last = [l for l in c["lines"] if re.match(r"CASE \w+ 80 ", l)]
            m = re.search(r'"rel": ([\d.e+-]+)', last[0]) if last else None
            out[tag] = float(m.group(1)) if m else None
        if tag.startswith("stock_"):
            for l in c["lines"]:
                d = json.loads(l.split(" ", 1)[1]); out[f"{tag}:" + d["path"]] = d.get("rel")
    return out
def _want(k): return k.startswith(("stock_cpu:", "gc_")) or ("stock" not in k and k.split("_", 1)[1] in SCORED)
def gates(obs):
    out = []
    for n, v in obs.items():
        if n.startswith("_"): continue
        r = [_rel(v).get(f"stock_cpu:{k}_512.pt") for k in ("grpo0.0", "rloo0.0")]
        out.append((f"{n}: the 512 token control matches stock TRL on the CPU", all(x is not None and x < 1e-3 for x in r), str(r)))
    return out
def table(obs):
    s = {n: _rel(v) for n, v in obs.items() if not n.startswith("_")}; keys = sorted({k for v in s.values() for k in v})
    return "\n".join(["| cell | " + " | ".join(s) + " |", "|---" * (len(s) + 1) + "|"] + [f"| {k} | " + " | ".join(str(v.get(k)) for v in s.values()) + " |" for k in keys])
def base_shows_defect(o): return any(v is None or v > 1e-2 for k, v in _rel(o).items() if _want(k))
def head_is_fixed(o): return all(v is not None and v < 1e-3 for k, v in _rel(o).items() if _want(k))
