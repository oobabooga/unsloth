#!/usr/bin/env python3
"""Criteria for probes/r23c_probe.py: a LoRA is merged into the int8 file, no 16-bit image model is fetched, no change without a LoRA."""
TITLE = "MiniMax-H3-Image with a LoRA uses the int8 file on Radeon, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def _dense(s, n): return [f for f in (s.get(n) or {}).get("transformer_files") or [] if "MiniMax-H3-Image" in f]


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); b = [a for a in ("B1", "BU") if a in q]
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("main fetches the 16-bit model", not b or any(_dense(q[a], "load_lora") for a in b), str(b))]


def head_is_worse(base, head):
    q = _runs({"head": head}); H, B = q.get("H1") or {}, q.get("B1") or {}
    why = [f"{a} {n}: {v['error'][:200]}" for a, s in q.items() if a[0] == "H" for n, v in s.items() if v.get("error")]
    if _dense(H, "load_lora"): why.append("the change fetched the 16-bit model")
    why += [f"{n} differs from main without a LoRA" for n in H if n.startswith("plain_") and (B.get(n) or {}).get("px") and H[n].get("px") != B[n]["px"]]
    return bool(why), "; ".join(why) or "reads the int8 file, unchanged without a LoRA"


def table(obs):
    q = _runs(obs); names = []; [names.append(n) for s in q.values() for n in s if n not in names]; out = ["| step | " + " | ".join(q) + " |", "|---|" + "---|" * len(q)]
    def cell(v):
        if v is None: return "-"
        if v.get("error"): t = v["error"][:160]
        elif "total" in v: t = f"plan {v['total']} GB"
        elif v.get("px"): t = f"{v.get('s_step')} s/step {v['px']}"
        else: t = f"{v.get('transformer_quant') or '16-bit'} {v.get('offload_policy') or ''} hub {v.get('hub_gb')} GB"
        return f"{v.get('s')} s, free {v.get('ram_free_gb')} GB, {t}".replace("|", "/")
    return "\n".join(out + [f"| {n} | " + " | ".join(cell(s.get(n)) for s in q.values()) + " |" for n in names])
